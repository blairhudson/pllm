pllm::openfhe::RecordDigest check_q54_private_delayed_admission(const CryptoContext<DCRTPoly>& context,
                                                              const std::string& tag, Q54RoleProfile role) {
    constexpr auto invalid = "generated Q54 private delayed attention requires full fourfold with diagnostics alone";
    const auto binding = q54_admission_binding(false, true, false, false, true, false, role);
    for (unsigned tuple = 0; tuple < 64; ++tuple) {
        const auto mode = [&](unsigned bit) { return (tuple & (1U << bit)) != 0; };
        const auto bind = [&] {
            return q54_admission_binding(mode(0), mode(1), mode(2), mode(3), mode(4), mode(5), role);
        };
        if (tuple == ((1U << 1) | (1U << 4))) {
            require(bind() == binding, "wrong private delayed Q54 admission tuple");
        } else {
            expect_refusal(context, invalid, bind);
        }
    }
    const bool refined = role == Q54RoleProfile::RefinedK4Pre64;
    const auto& epoch = generated_q54_epoch(false, false, true, false, role);
    const auto other_role = refined ? Q54RoleProfile::DelayedK1 : Q54RoleProfile::RefinedK4Pre64;
    const auto& other_private_epoch = generated_q54_epoch(false, false, true, false, other_role);
    const auto challenged = binding + std::string(32, 'c');
    const auto legacy = q54_admission_binding(false, true, false, false, true);
    const bool compact = role == Q54RoleProfile::CompactK4Pre64;
    const std::string expected_pin = compact ? "dec0b8c56ca0b4ab513f76d25669e9dc29ba1661fdfa49882d8a23bb45e80359"
                                    : refined ? "5fbca9e65fca10b78efd2cd6ab5c5c297c99cd5a74065704300edfac809e965c"
                                            : legacy.substr(1, 64);
    const auto expected_domain = compact ? "pllm/openfhe/q54-compact48-k4-pre64-admission/v1:"
                                : refined ? "pllm/openfhe/q54-private-refined-k4-pre64-admission/v1:"
                                         : "pllm/openfhe/q54-private-delayed-attention-admission/v1:";
    auto suffix = legacy.substr(65);
    if (compact) {
        suffix.replace(64 + 3 * sizeof(uint16_t), 6, "\x30\0\x03\0\x45\0", 6);
    }
    const auto marker = compact ? 113 : refined ? 117 : 127;
    require(epoch.admit == marker && epoch.bound == marker - 1 &&
                binding == std::string(1, compact ? '\x0c' : refined ? '\x0a' : '\x08') +
                               expected_domain + expected_pin + suffix,
            "wrong private delayed Q54 admission route");
    // Use the parser's actual common prefix with a stand-in for its local
    // phase trace. No provider plan is needed to test offer isolation.
    const auto parser_only = q54_delayed_parser_admission_prefix() + std::string(256, 't');
    for (const auto& arm : {std::make_pair(&q54_fourfold_epoch, legacy), std::make_pair(&q54_delayed_epoch, parser_only),
                            std::make_pair(&other_private_epoch,
                                q54_admission_binding(false, true, false, false, true, false, other_role))}) {
        const auto* other_epoch = arm.first;
        const auto& other = arm.second;
        const auto other_offer = other + std::string(32, 'c');
        std::istringstream old_wire(std::string(1, other_epoch->admit) + other_offer);
        expect_refusal(context, epoch.error(" evaluator binding mismatch"),
                       [&] { epoch.read_admission(old_wire, binding); });
        std::istringstream private_wire(std::string(1, epoch.admit) + challenged);
        expect_refusal(context, other_epoch->error(" evaluator binding mismatch"),
                       [&] { other_epoch->read_admission(private_wire, other); });
        // Changing the outer marker does not turn another offer into this route.
        std::istringstream relabeled(std::string(1, epoch.admit) + other_offer);
        expect_refusal(context, epoch.error(" evaluator binding mismatch"),
                       [&] { epoch.read_admission(relabeled, binding); });
        require(epoch.confirmation(challenged, tag) != other_epoch->confirmation(challenged, tag),
                "private delayed Q54 epoch reused another domain");
    }

    std::istringstream echo(challenged + tag);
    std::ostringstream evaluator;
    const auto confirmed = epoch.confirm_evaluator(challenged, echo, evaluator);
    pllm::openfhe::require_end_of_key_stream(echo);
    std::istringstream offer(evaluator.str());
    const auto admission = epoch.read_admission(offer, binding);
    std::ostringstream request;
    const auto session = epoch.bind_client(request, offer, admission, tag);
    pllm::openfhe::require_end_of_key_stream(offer);
    require(admission == challenged && confirmed.tag == tag && session == confirmed.session &&
                request.str() == challenged + tag,
            "private delayed Q54 admission did not confirm its echo");

    const auto ack = evaluator.str().substr(1 + challenged.size());
    auto changed = challenged;
    changed.back() ^= 1;
    for (const auto& replay :
         {std::make_pair(changed, tag), std::make_pair(challenged, std::string(32, 'b'))}) {
        std::istringstream stale(ack);
        std::ostringstream discarded;
        expect_refusal(context, epoch.error(" evaluator did not confirm the key epoch binding"),
                       [&] { epoch.bind_client(discarded, stale, replay.first, replay.second); });
    }
    return session;
}

// Stream the real frames through an anonymous file; only the production
// receiver owns an in-memory copy of the complete reply.
template <typename Write>
int q54_delayed_fixture_reader(const Write& write) {
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::tmpfile(), &std::fclose);
    require(file != nullptr, "could not open private delayed Q54 fixture file");
    const int fd = fileno(file.get());
    {
        GeneratedQ54Output output(fd);
        write(output.stream());
        output.finish();
    }
    require(lseek(fd, 0, SEEK_SET) == 0, "could not rewind private delayed Q54 fixture file");
    const int reader = dup(fd);
    require(reader >= 0, "could not duplicate private delayed Q54 fixture descriptor");
    return reader;
}

uint64_t q54_delayed_marker(const CiphertextImpl<DCRTPoly>& value) {
    return value.GetElements().front().GetAllElements().front()[0].ConvertToInt();
}

void mark_q54_delayed_operand(CiphertextImpl<DCRTPoly>& value, uint64_t mark) {
    value.GetElements().front().GetAllElements().front()[0] = NativeInteger(mark);
}

using Q54DelayedRequestDigests =
    std::array<std::array<pllm::openfhe::RecordDigest, 2>, pllm::openfhe::ReplyTranscript::phases>;

Q54DelayedRequestDigests check_q54_delayed_request_frames(const CryptoContext<DCRTPoly>& context,
                                                        const std::string& tag) {
    using namespace pllm::openfhe;
    Q54DelayedRequestDigests digests{};
    for (uint32_t phase = 0; phase < digests.size(); ++phase) {
        for (const auto role : {Q54RequestOperand::Source, Q54RequestOperand::Skip}) {
            const auto kind = static_cast<uint32_t>(role);
            const auto mark = 2 * phase + kind + 1;
            RecordDigest written{};
            OwnedProbeFd reader(q54_delayed_fixture_reader([&](std::ostream& request) {
                auto value = synthetic_q54_operand(context, tag, q54_request_towers(role));
                mark_q54_delayed_operand(*value, mark);
                written = write_q54_request_operand(request, context, tag, phase, role, value);
            }));
            PipeInputBuffer buffer(reader.get());
            std::istream request(&buffer);
            auto& verified = digests[phase][kind];
            const auto value = read_q54_request_operand(request, context, tag, phase, role, &verified);
            require_end_of_key_stream(request);
            require(verified == written && q54_delayed_marker(*value) == mark,
                    "private delayed Q54 request frame did not bind its operand");
        }
    }
    return digests;
}

uint32_t q54_delayed_reply_marker(uint32_t phase, uint32_t kind) {
    return 100 * (phase + 1) + 4 * (kind + 1);
}

void append_q54_delayed_fixture_phase(pllm::openfhe::ReplySpool& spool,
                                      const pllm::openfhe::ReplyTranscript& transcript,
                                      const CryptoContext<DCRTPoly>& context, const std::string& tag, uint32_t phase,
                                      const pllm::openfhe::RecordDigest& input, bool fail_callback = false) {
    constexpr auto callback_error = "injected private delayed Q54 residual callback refusal";
    const auto make = [&](uint32_t towers, uint64_t mark) {
        auto value = synthetic_q54_operand(context, tag, towers);
        mark_q54_delayed_operand(*value, mark);
        return value;
    };
    const auto mark = q54_delayed_reply_marker(phase, 0);
    const auto binding = q54_binding(q54_generated_plan_digest, tag, phase, Q54Custody::Kind::Residual);
    auto original = make(20, mark);
    const auto* identity = original.get();
    const std::weak_ptr<CiphertextImpl<DCRTPoly>> original_owner = original;
    GeneratedQ54TailInput tail(context, binding, std::move(original));
    GeneratedQ54TailRetirement retirement;
    retirement.track(tail);
    require(!original && !original_owner.expired(), "private delayed Q54 tail did not take its original");
    const auto before = spool.written_bytes();
    unsigned step = 0;
    const auto run = [&] {
        auto replies = std::move(tail).evaluate(context, binding,
            [&](Ciphertext<DCRTPoly> value) {
                require(step++ == 1 && value.get() == identity && value.use_count() == 1 &&
                            !original_owner.owner_before(value) && !value.owner_before(original_owner) &&
                            spool.written_bytes() == before + transcript.frame_bytes(3 * phase),
                        "private delayed Q54 RMS did not follow the residual append");
                mark_q54_delayed_operand(*value, mark + 1);
                return make(10, q54_delayed_reply_marker(phase, 1));
            },
            [&](const Ciphertext<DCRTPoly>& norm) {
                require(step++ == 2 && original_owner.expired() &&
                            q54_delayed_marker(*norm) == q54_delayed_reply_marker(phase, 1),
                        "private delayed Q54 original survived into MLP");
                return make(2, q54_delayed_reply_marker(phase, 2));
            },
            [&](Ciphertext<DCRTPoly> delta, Ciphertext<DCRTPoly> skip) {
                require(step++ == 3 && skip.use_count() == 1 && q54_delayed_marker(*skip) == mark,
                        "private delayed Q54 skip did not come from the seal");
                return delta;
            },
            [&](const CiphertextImpl<DCRTPoly>& value) {
                require(step++ == 0 && &value == identity && !original_owner.expired() &&
                            q54_delayed_marker(value) == mark && value.GetLevel() == 34 &&
                            spool.written_bytes() == before,
                        "private delayed Q54 const callback did not borrow the original before RMS");
                require(!fail_callback, callback_error);
                spool.append_residual(phase, input, [&](std::ostream& frame, uint32_t index) {
                    require(index == 3 * phase, "wrong private delayed Q54 residual frame index");
                    write_refresh_ciphertext_payload(frame, context, value, 20);
                });
            });
        retirement.require_retired();
        retirement.track_replies(replies);
        expect_refusal(context, "Q54 previous reply pair is live", [&] { retirement.require_retired(); });
        retire_q54_reply_pair(spool, context, tag, phase, input, std::move(replies));
        retirement.require_retired();
        require(step == 4 && spool.written_bytes() ==
                    before + transcript.frame_bytes(3 * phase) + transcript.frame_bytes(3 * phase + 1) +
                    transcript.frame_bytes(3 * phase + 2),
                "private delayed Q54 reply pair did not follow its residual");
    };
    if (fail_callback) {
        expect_refusal(context, callback_error, run);
        retirement.require_retired();
        require(step == 1 && spool.written_bytes() == before, "private delayed Q54 callback failure advanced the tail");
    } else {
        run();
    }
}

void check_q54_delayed_result_writer(const CryptoContext<DCRTPoly>& context, StagedQ54Result staged,
                                     Q54DecodeDiagnostics diagnostics) {
    std::ostringstream result;
    write_generated_q54_delayed_result(result, staged, diagnostics);
    const auto bytes = std::move(result).str();
    require(bytes.size() == 295008, "wrong private delayed Q54 result length");
    std::istringstream wire(bytes);
    for (const double slot : staged) {
        require(read_f64(wire, "short private delayed Q54 result") == slot, "wrong private delayed Q54 result slot");
    }
    for (uint32_t index = 0; index < 6; ++index) {
        const auto& entry = diagnostics[index];
        require(read_f64(wire, "short private delayed Q54 diagnostic") == entry.actual_scale,
                "wrong private delayed Q54 diagnostic scale");
        for (unsigned byte = 0; byte < 4; ++byte) {
            require(wire.get() == ((static_cast<uint32_t>(entry.log_error) >> (8 * byte)) & 0xff),
                    "wrong private delayed Q54 diagnostic log error");
        }
        require(wire.get() == 1 && wire.get() == index / 2 && wire.get() == index % 2 &&
                    wire.get() == (index % 2 ? 52 : 44),
                "wrong private delayed Q54 diagnostic version, phase, kind or level");
    }
    pllm::openfhe::require_end_of_key_stream(wire);

    std::ostringstream rejected;
    const auto terminal = diagnostics.back();
    diagnostics.back().level = 44;
    expect_refusal(context, "invalid staged generated Q54 delayed diagnostic",
                   [&] { write_generated_q54_delayed_result(rejected, staged, diagnostics); });
    diagnostics.back() = terminal;
    require(rejected.str().empty(), "private delayed Q54 writer published before checking final diagnostic");
    staged.back() = std::numeric_limits<double>::quiet_NaN();
    expect_refusal(context, "invalid staged generated Q54 slots",
                   [&] { write_generated_q54_delayed_result(rejected, staged, diagnostics); });
    staged.pop_back();
    expect_refusal(context, "invalid staged generated Q54 slots",
                   [&] { write_generated_q54_delayed_result(rejected, staged, diagnostics); });
    require(rejected.str().empty(), "private delayed Q54 writer published invalid staged slots");
}

void check_q54_delayed_stage_refusals(const CryptoContext<DCRTPoly>& context, const std::string& tag,
                                     const Q54DelayedRequestDigests& digests,
                                     const pllm::openfhe::ReplyTranscript::Inputs& inputs) {
    using namespace pllm::openfhe;
    const auto q20 = std::make_shared<DCRTPoly::Params>(16, 20, 20);
    const auto prefix = [&](uint32_t towers) {
        return std::make_shared<DCRTPoly::Params>(16, q20->GetParamPartition(0, towers - 1));
    };
    const auto transcript = ReplyTranscript::with_residual("no-key delayed stage faults", tag,
                                                          {q20, prefix(10), prefix(2)});
    auto writer = transcript;
    std::ostringstream wire;
    for (uint32_t index = 0; index < writer.frame_count(); ++index) {
        writer.write(wire, index, inputs[index / 3], [&](std::ostream& frame, uint32_t) {
            const std::string bytes(writer.frame_bytes(index), static_cast<char>(index));
            frame.write(bytes.data(), bytes.size());
        });
    }
    writer.write_commit(wire);
    const auto committed = std::move(wire).str();
    const auto reject = [&](const std::string& bytes, const ReplyTranscript::Inputs& expected, const char* error) {
        std::istringstream reply(bytes);
        bool closed = false;
        bool decoded = false;
        StagedQ54Result staged;
        expect_refusal(context, error, [&] {
            staged = stage_generated_q54_reply(reply, transcript, expected, [&] { closed = true; },
                [&](std::istream&, uint32_t) {
                    decoded = true;
                    return std::vector<double>(refresh_slots);
                }, true);
        });
        require(!closed && !decoded && staged.empty(), "private delayed Q54 fault reached decoding or staging");
    };
    for (const auto& changed : {bind_q54_reply_inputs(digests[0][0], digests[1][1]),
                                bind_q54_reply_inputs(digests[1][0], digests[0][1]),
                                bind_q54_reply_inputs(digests[1][1], digests[1][0])}) {
        auto expected = inputs;
        expected[1] = changed;
        reject(committed, expected, "private reply commit mismatch");
    }
    auto swapped = committed;
    std::swap_ranges(swapped.begin(), swapped.begin() + transcript.frame_bytes(0),
                     swapped.begin() + transcript.bytes() / ReplyTranscript::phases);
    reject(swapped, inputs, "private reply commit mismatch");
    reject(committed.substr(0, transcript.bytes() - 1), inputs, "short mixed reply");
}

void check_q54_private_delayed_reply(const CryptoContext<DCRTPoly>& context) {
    using namespace pllm::openfhe;
    constexpr auto role = Q54RoleProfile::DelayedK1;
    const std::string tag(32, 'a');
    const auto session = check_q54_private_delayed_admission(context, tag, role);
    const auto digests = check_q54_delayed_request_frames(context, tag);
    ReplyTranscript::Inputs inputs{};
    for (uint32_t phase = 0; phase < inputs.size(); ++phase) {
        const auto& [source, skip] = digests[phase];
        inputs[phase] = bind_q54_reply_inputs(source, skip);
    }
    const auto transcript = q54_reply_transcript(context, session, tag, false, false, true, false, role);
    const auto legacy = q54_reply_transcript(context, session, tag, false, false, true);
    auto replay_session = session;
    replay_session.back() ^= 1;
    require(transcript.frame_count() == 9 && transcript.bytes() == (192ULL << 20) + 72 &&
                transcript.root() != legacy.root() &&
                transcript.root() != q54_reply_transcript(context, replay_session, tag, false, false, true, false, role).root() &&
                transcript.root() != q54_reply_transcript(context, session, std::string(32, 'b'),
                                                          false, false, true, false, role).root() &&
                inputs[0] != inputs[1] && inputs[0] != inputs[2] && inputs[1] != inputs[2],
            "wrong private delayed Q54 transcript geometry, domain or phase binding");
    {
        ReplySpool failed(transcript);
        append_q54_delayed_fixture_phase(failed, transcript, context, tag, 0, inputs[0], true);
        std::istringstream request;
        std::ostringstream reply;
        expect_refusal(context, "incomplete private reply spool", [&] {
            failed.finish(request, reply, [] { throw std::logic_error("callback fault reached retirement barrier"); });
        });
        require(reply.str().empty(), "private delayed Q54 callback fault published reply bytes");
    }
    check_q54_delayed_stage_refusals(context, tag, digests, inputs);

    OwnedProbeFd receive(q54_delayed_fixture_reader([&](std::ostream& reply) {
        ReplySpool spool(transcript);
        for (uint32_t phase = 0; phase < inputs.size(); ++phase) {
            append_q54_delayed_fixture_phase(spool, transcript, context, tag, phase, inputs[phase]);
        }
        bool retired = false;
        std::istringstream request;
        spool.finish(request, reply, [&] {
            require(request.eof() && !request.bad() && spool.written_bytes() == transcript.bytes(),
                    "private delayed Q54 retirement barrier ran before request EOF or complete pairs");
            check_no_keys(context);
            retired = true;
        });
        require(retired, "private delayed Q54 commit skipped the retirement barrier");
    }));
    const auto fd = receive.get();
    PipeInputBuffer buffer(fd);
    std::istream reply(&buffer);
    uint32_t decoded = 0;
    Q54DecodeDiagnostics diagnostics{};
    auto staged = stage_generated_q54_reply(reply, transcript, inputs, [&] {
        require(reply.eof() && !reply.bad(), "private delayed Q54 closed before verified EOF");
        receive.close_checked("could not close private delayed Q54 reply descriptor");
    }, [&](std::istream& frame, uint32_t index) {
        require(index == decoded++ && receive.get() == -1 && fcntl(fd, F_GETFD) == -1 && errno == EBADF,
                "private delayed Q54 decoded before close or out of order");
        constexpr std::array<uint32_t, 3> towers{20, 10, 2};
        constexpr std::array<uint32_t, 3> levels{34, 44, 52};
        const auto phase = index / 3;
        const auto kind = index % 3;
        const std::array<uint32_t, 3> outputs{6 + phase, 2 * phase, 2 * phase + 1};
        const auto layout = q54_reply_frame(index, true);
        require(layout.towers == towers[kind] && layout.output == outputs[kind] && layout.divide_by_four == (kind != 1),
                "wrong private delayed Q54 frame layout or division flag");
        const auto value = read_refresh_ciphertext(frame, context, tag, layout.towers, refresh_slots, true);
        check_continuation_state(context, value, layout.towers, true);
        const auto mark = q54_delayed_marker(*value);
        require(value->GetLevel() == levels[kind] && mark == q54_delayed_reply_marker(phase, kind),
                "wrong private delayed Q54 frame level, phase or marker");
        if (kind != 0) {
            diagnostics[layout.output] = {value->GetScalingFactor(), -static_cast<int32_t>(mark),
                                          static_cast<uint8_t>(value->GetLevel())};
        }
        return std::vector<double>(refresh_slots, layout.divide_by_four ? mark / 4.0 : mark);
    }, true);
    require(decoded == 9 && staged.size() == 9 * refresh_slots, "wrong private delayed Q54 staged slot count");
    for (uint32_t phase = 0; phase < 3; ++phase) {
        const std::array<double, 3> expected{q54_delayed_reply_marker(phase, 0) / 4.0,
                                            double(q54_delayed_reply_marker(phase, 1)),
                                            q54_delayed_reply_marker(phase, 2) / 4.0};
        const std::array<uint32_t, 3> outputs{6 + phase, 2 * phase, 2 * phase + 1};
        for (uint32_t kind = 0; kind < 3; ++kind) {
            const auto first = staged.begin() + outputs[kind] * refresh_slots;
            require(std::all_of(first, first + refresh_slots, [&](double slot) { return slot == expected[kind]; }),
                    "private delayed Q54 staged output did not scatter by phase and kind");
        }
    }
    check_q54_delayed_result_writer(context, std::move(staged), diagnostics);
}
