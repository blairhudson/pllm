#include "pipe_admission.h"

#include <chrono>
#include <cstdio>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
enum class Outcome { Passed, AdmissionFailed, ExitTimedOut, Failed };

bool wait_for_ack(int fd, Clock::time_point deadline) {
    pollfd pending{fd, POLLIN, 0};
    while (true) {
        const auto now = Clock::now();
        if (now >= deadline) {
            return false;
        }
        const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - now);
        const int ready = poll(&pending, 1, static_cast<int>(remaining.count()));
        if (ready < 0 && errno == EINTR) {
            continue;
        }
        return ready == 1 && (pending.revents & POLLIN) && Clock::now() < deadline;
    }
}

Outcome test_admission(bool stall_after_ack) {
    constexpr char admitted = 126;
    constexpr char ciphertext = 'c';
    constexpr std::array<char, 32> challenge{'n', 'o', 'n', 'c', 'e'};
    int reply[2], request[2];
    if (pipe(reply) != 0) {
        return Outcome::Failed;
    }
    if (pipe(request) != 0) {
        close(reply[0]);
        close(reply[1]);
        return Outcome::Failed;
    }
    const auto deadline = Clock::now() + 2s;
    const auto client = fork();
    if (client < 0) {
        close(reply[0]);
        close(reply[1]);
        close(request[0]);
        close(request[1]);
        return Outcome::Failed;
    }
    if (client == 0) {
        close(reply[1]);
        close(request[0]);
        std::array<char, 32> received;
        char next = 0;
        const bool good = pllm::openfhe::read_pipe_admission(reply[0], admitted, received) &&
                          received == challenge &&
                          write(request[1], &admitted, 1) == 1 &&
                          read(reply[0], &next, 1) == 1 && next == ciphertext;
        if (good && stall_after_ack) {
            for (;;) {
                pause();
            }
        }
        _exit(good ? 0 : 1);
    }

    close(reply[0]);
    close(request[1]);
    // Keep the reply pipe open after 33 bytes. An evaluator cannot send the
    // first ciphertext byte until the client has read admission and replied.
    char ack = 0;
    const bool completed = write(reply[1], &admitted, 1) == 1 &&
                           write(reply[1], challenge.data(), challenge.size()) ==
                               static_cast<ssize_t>(challenge.size()) &&
                           wait_for_ack(request[0], deadline) &&
                           read(request[0], &ack, 1) == 1 && ack == admitted &&
                           write(reply[1], &ciphertext, 1) == 1;
    close(reply[1]);
    close(request[0]);
    int status = 0;
    while (completed && Clock::now() < deadline) {
        const auto waited = waitpid(client, &status, WNOHANG);
        if (waited == client) {
            return Clock::now() < deadline && WIFEXITED(status) && WEXITSTATUS(status) == 0
                ? Outcome::Passed : Outcome::Failed;
        }
        if (waited < 0 && errno != EINTR) {
            return Outcome::Failed;  // No waitable child; do not signal a stale PID.
        }
        if (waited == 0) {
            poll(nullptr, 0, 1);
        }
    }
    // Only the forced cleanup path waits after the deadline. The child is a
    // direct fork with no descendants and only interruptible pipe IO/pause.
    if (kill(client, SIGKILL) != 0 && errno != ESRCH) {
        return Outcome::Failed;
    }
    pid_t reaped;
    do {
        reaped = waitpid(client, &status, 0);
    } while (reaped < 0 && errno == EINTR);
    if (reaped != client) {
        return Outcome::Failed;
    }
    if (!completed) {
        return Outcome::AdmissionFailed;
    }
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL ? Outcome::ExitTimedOut : Outcome::Failed;
}

}  // namespace

int main() {
    if (signal(SIGPIPE, SIG_IGN) == SIG_ERR || test_admission(false) != Outcome::Passed) {
        std::fputs("pipe admission and child exit did not complete before the watchdog\n", stderr);
        return 1;
    }
    if (test_admission(true) != Outcome::ExitTimedOut) {
        std::fputs("post-ACK stall did not hit the exit watchdog and retire\n", stderr);
        return 1;
    }
    return 0;
}
