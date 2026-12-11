#include "pipe_admission.h"

#include <cstdio>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>

int main() {
    constexpr char admitted = 126;
    constexpr char ciphertext = 'c';
    constexpr std::array<char, 32> challenge{'n', 'o', 'n', 'c', 'e'};
    if (signal(SIGPIPE, SIG_IGN) == SIG_ERR) {
        return 1;
    }
    int reply[2], request[2];
    if (pipe(reply) != 0 || pipe(request) != 0) {
        return 1;
    }
    const auto client = fork();
    if (client < 0) {
        return 1;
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
        _exit(good ? 0 : 1);
    }

    close(reply[0]);
    close(request[1]);
    // Keep the reply pipe open after 33 bytes. An evaluator cannot send the
    // first ciphertext byte until the client has read admission and replied.
    pollfd watchdog{request[0], POLLIN, 0};
    char ack = 0;
    const bool completed = write(reply[1], &admitted, 1) == 1 &&
                           write(reply[1], challenge.data(), challenge.size()) ==
                               static_cast<ssize_t>(challenge.size()) &&
                           poll(&watchdog, 1, 2000) == 1 && (watchdog.revents & POLLIN) &&
                           read(request[0], &ack, 1) == 1 && ack == admitted &&
                           write(reply[1], &ciphertext, 1) == 1;
    if (!completed) {
        std::fputs("client did not answer the 33-byte admission before the watchdog\n", stderr);
        kill(client, SIGKILL);
    }
    close(reply[1]);
    close(request[0]);
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(client, &status, 0);
    } while (waited < 0 && errno == EINTR);
    return completed && waited == client && WIFEXITED(status) && WEXITSTATUS(status) == 0 ? 0 : 1;
}
