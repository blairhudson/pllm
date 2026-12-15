// Private, serial allocation-parser fixture. No evaluator arithmetic or secret keys.
constexpr std::string_view q54_registry_epoch = "0123456789abcdef0123456789abcdef";
constexpr auto q54_registry_record_bytes = q54_rms_key_limbs * alloc::mib;
constexpr auto q54_registry_header_bytes = 8 + q54_registry_epoch.size();
constexpr auto q54_registry_frame_bytes = q54_registry_header_bytes + q54_registry_record_bytes + 32;
static_assert(q54_registry_record_bytes == 296 * alloc::mib);

struct Q54RegistryWirePin {
    int32_t shift;  // Zero is relin, not a rotation.
    uint32_t id;
    std::string_view digest;
};

// IDs: 5**shift mod 2**18, in parser admission order with relin last.
// Digests: Python hashlib.blake2b(digest_size=32) over the NUL-terminated
// spool domain, epoch, LE u64 (id, 2, 131072, 296 MiB), independently
// reconstructed ordered Q/P (prime, least root) LE u64 pairs, and payload.
constexpr std::array<Q54RegistryWirePin, 9> q54_registry_pins{{
    {-32, 217217, "8afee6d6be226c546d832336e40632a049c7001875ae04b97200e592c8b745e0"},
    {1,        5, "20fefa0144edf6e1de31e2f90724e7948148ba947b6f6c14a54c507df6a4cd63"},
    {4,      625, "8b6b68e2e295fb9d8c570249aa8445c5afe7aa600f23869e22e985c6a86c3448"},
    {32,   61313, "cd9a98025e9bc00cf2027d0343a4c6ee5cecc66a7f83e245a9370714f1b61c25"},
    {64,  139009, "90fff028231b17a3aa9703f98b6a5643c699c7625eb4e19cdf05da3a4594e80e"},
    {256, 162817, "5c7d27215cc8dde517b73728dc9361aa1455ffde760913ec8b47be77d94ed3c4"},
    {512,  63489, "dbf4c609588548f64eaf6c1de858c31b0878df184abf2e7604422231ea5bb0ba"},
    {2048, 253953, "066b869a99ee9792b0eb4d20529c0d6778329f26c75adddd029ae81ff65cfb42"},
    {0,        0, "db254b130916d38d98d719706f0fd6d4dc6352e93f74897ecb91311b08f6c747"},
}};

constexpr uint64_t q54_registry_marker(uint32_t id, std::size_t limb) {
    return (uint64_t{id} + 1) * 512 + limb;
}

class Q54RegistryWire : public std::streambuf {
    static constexpr auto size = q54_registry_pins.size() * q54_registry_frame_bytes;

    static char word_byte(uint64_t word, std::size_t offset) {
        return static_cast<char>((word >> (8 * offset)) & 0xff);
    }

    static unsigned nibble(char c) {
        return c <= '9' ? c - '0' : c - 'a' + 10;
    }

    // One marker word per limb; every other coefficient is zero. Fill the
    // consumer's own buffer, including reads that straddle a limb or frame.
    static std::size_t emit(char* out, std::size_t available, std::size_t position) {
        const auto& pin = q54_registry_pins[position / q54_registry_frame_bytes];
        const auto offset = position % q54_registry_frame_bytes;
        if (offset < 8) {
            const auto count = std::min(available, 8 - offset);
            for (std::size_t i = 0; i < count; ++i)
                out[i] = word_byte(pin.id, offset + i);
            return count;
        }
        if (offset < q54_registry_header_bytes) {
            const auto count = std::min(available, q54_registry_header_bytes - offset);
            std::memcpy(out, q54_registry_epoch.data() + (offset - 8), count);
            return count;
        }
        const auto payload = offset - q54_registry_header_bytes;
        if (payload < q54_registry_record_bytes) {
            const auto byte = payload % alloc::mib;
            const auto count = std::min(available, alloc::mib - byte);
            std::memset(out, 0, count);
            const auto marker = q54_registry_marker(pin.id, payload / alloc::mib);
            for (std::size_t i = 0; i < count && byte + i < 8; ++i)
                out[i] = word_byte(marker, byte + i);
            return count;
        }
        const auto count = std::min(available, q54_registry_frame_bytes - offset);
        for (std::size_t i = 0; i < count; ++i) {
            const auto j = 2 * (payload - q54_registry_record_bytes + i);
            out[i] = static_cast<char>(16 * nibble(pin.digest[j]) + nibble(pin.digest[j + 1]));
        }
        return count;
    }

    std::streamsize xsgetn(char* out, std::streamsize requested) override {
        const auto total = std::min(static_cast<std::size_t>(requested), size - position_);
        for (std::size_t done = 0; done < total;) {
            const auto count = emit(out + done, total - done, position_);
            position_ += count;
            done += count;
        }
        return static_cast<std::streamsize>(total);
    }

    int_type underflow() override {
        if (position_ == size)
            return traits_type::eof();
        char byte;
        emit(&byte, 1, position_);
        return traits_type::to_int_type(byte);
    }

    int_type uflow() override {
        const auto next = underflow();
        if (!traits_type::eq_int_type(next, traits_type::eof()))
            ++position_;
        return next;
    }

    std::size_t position_ = 0;
};

constexpr int32_t q54_registry_no_shift = -1;

struct Q54RegistryStage {
    KeyStage stage;
    const char* name;
    std::array<int32_t, 7> shifts;
    std::array<uint32_t, 4> towers;
    std::size_t held;
    std::array<std::size_t, 2> first_reads_reloads, later_reads_reloads;
};

// Held backing at actual enter() sites: before source ingress; delayed gamma;
// two projected tiles; both queries plus score/value after raw KV retirement;
// and the sole residual in GeneratedQ54TailInput before consumption.
constexpr std::array<Q54RegistryStage, 5> q54_registry_stages{{
    {KeyStage::Norm, "norm", {0, 4, 32, 64, 256, 512, 2048}, {}, 0, {7, 0}, {1, 1}},
    {KeyStage::Qkv, "qkv", {4, 32, q54_registry_no_shift}, {46}, 92, {0, 0}, {0, 0}},
    {KeyStage::Repack, "repack", {-32, 1, 4, 2048, q54_registry_no_shift}, {44, 44}, 176, {3, 1}, {3, 3}},
    {KeyStage::Attention, "attention", {0, 4, 32, 64, 256, 512, q54_registry_no_shift},
     {43, 43, 43, 24}, 306, {5, 5}, {5, 5}},
    {KeyStage::Mlp, "mlp", {0, 32, 64, 256, 512, 2048, q54_registry_no_shift}, {20}, 40, {1, 1}, {1, 1}},
}};

using Q54RegistryKey = EvalKey<DCRTPoly>::element_type;

struct Q54RegistryIdentity {
    uint32_t id = 0;
    const Q54RegistryKey* address = nullptr;
    std::weak_ptr<Q54RegistryKey> owner;
    RmsKeyGenerations limbs{};

    bool matches(const Q54RegistryIdentity& other) const {
        return id == other.id && address == other.address && limbs == other.limbs &&
               !owner.owner_before(other.owner) && !other.owner.owner_before(owner);
    }
};

using Q54RegistryInventory = std::array<Q54RegistryIdentity, 7>;

const Q54RegistryIdentity* q54_registry_find(const Q54RegistryInventory& entries, uint32_t id) {
    const auto found = std::find_if(entries.begin(), entries.end(),
                                    [id](const auto& entry) { return entry.address && entry.id == id; });
    return found == entries.end() ? nullptr : &*found;
}

using Q54RegistryHeld = std::array<Ciphertext<DCRTPoly>, 4>;
using Q54RegistryHeldIds = std::array<RmsEndpoint, 4>;

std::size_t q54_registry_cover(const Q54RegistryInventory& keys, const Q54RegistryHeld& held,
                               const Q54RegistryHeldIds& expected) {
    std::array<uint64_t, 7 * q54_rms_key_limbs + 306> live{};
    std::size_t count = 0;
    const auto append = [&](const auto& parts) {
        for (const auto& part : parts) {
            for (const auto id : part) {
                if (id) {
                    require(count < live.size(), "Q54 registry live witness overflow");
                    live[count++] = id;
                }
            }
        }
    };
    for (std::size_t i = 0; i < held.size(); ++i) {
        const auto& value = held[i];
        require((!value || value.use_count() == 1) &&
                    (value ? q54_endpoint_ids(value) : RmsEndpoint{}) == expected[i],
                "Q54 registry held endpoint backing changed");
        append(expected[i]);
    }
    const auto held_count = count;
    for (const auto& key : keys)
        append(key.limbs);
    std::sort(live.begin(), live.begin() + count);
    require(alloc::covers_live_limbs(live.data(), count) && alloc::live_limb_bytes() == count * alloc::mib,
            "Q54 registry live generations do not cover the ledger");
    return held_count;
}

struct Q54RegistryBirths {
    uint64_t first = 0, last = 0;
};

bool q54_registry_serial_loads(uint64_t last_retirement, const std::array<Q54RegistryBirths, 7>& births,
                               std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (births[i].first <= last_retirement || births[i].last < births[i].first)
            return false;
        last_retirement = births[i].last;
    }
    return true;
}

void q54_registry_check_transition(const Q54RegistryInventory& before, const Q54RegistryInventory& after,
                                   uint64_t start, uint64_t end, std::size_t imports, bool controls) {
    uint64_t last_retirement = start;
    for (const auto& key : before) {
        if (!key.address)
            continue;
        if (const auto* kept = q54_registry_find(after, key.id)) {
            require(key.matches(*kept) && !key.owner.expired(), "Q54 registry retained key identity changed");
            continue;
        }
        require(key.owner.expired(), "Q54 registry dropped key still has an owner");
        for (const auto& part : key.limbs) {
            for (const auto birth : part) {
                const auto death = q54_rms_lifetime(birth).death;
                require(start < death && death < end, "Q54 registry retirement outside the stage window");
                last_retirement = std::max(last_retirement, death);
            }
        }
    }

    // after is in ascending physical-ID order (including relin ID zero).
    // Each new generation must survive to the boundary; exact birth count
    // plus disjoint ranges rules out eager backing for the next import.
    std::array<Q54RegistryBirths, 7> births{};
    std::size_t count = 0;
    for (const auto& key : after) {
        if (!key.address || q54_registry_find(before, key.id))
            continue;
        auto& range = births.at(count++);
        range.first = end;
        for (const auto& part : key.limbs) {
            for (const auto birth : part) {
                require(start < birth && birth < end && !q54_rms_lifetime(birth).death,
                        "Q54 registry import lacks fresh live generations");
                range.first = std::min(range.first, birth);
                range.last = std::max(range.last, birth);
            }
        }
    }
    require(count == imports && q54_registry_serial_loads(last_retirement, births, count),
            "Q54 registry import ordering or retirement differs");
    if (controls) {
        require(count >= 2 && last_retirement > start, "Q54 registry missing ordering control observations");
        require(!q54_registry_serial_loads(births[0].first + 1, births, count),
                "Q54 registry accepted retirement after import started");
        std::swap(births[0], births[1]);
        require(!q54_registry_serial_loads(last_retirement, births, count), "Q54 registry accepted reordered imports");
    }
}

bool q54_registry_io_matches(std::array<uint64_t, 2> actual, std::array<std::size_t, 2> expected) {
    return actual[0] == expected[0] * q54_registry_record_bytes &&
           actual[1] == expected[1] * q54_registry_record_bytes;
}

bool q54_registry_budget_fits(std::size_t nonlimb) {
    return nonlimb <= std::numeric_limits<std::size_t>::max() - alloc::fixed_bytes &&
           alloc::joint_attention_scratch_fits(alloc::fixed_bytes + nonlimb);
}

void q54_registry_report(const char* site, unsigned phase, const alloc::Step& step, std::size_t held,
                         std::size_t before, std::size_t after, std::array<uint64_t, 2> io) {
    const auto peak_limbs = held + std::max(before, after) * q54_rms_key_limbs;
    const auto limb_bytes = peak_limbs * alloc::mib;
    // Compare independently charged subtotals; their maxima need not occur
    // at the same event. Seven slots include any in-progress import.
    // Charge the full evaluator fixed reservation and the retained RMS audit.
    // The independent measured peak retains the ledger's RMS fixed charge.
    require(q54_registry_budget_fits(step.rms_nonlimb_peak_bytes) &&
                step.peak >= alloc::rms_fixed_bytes + limb_bytes &&
                step.peak <= alloc::rms_fixed_bytes + limb_bytes + step.rms_nonlimb_peak_bytes,
            "Q54 registry arithmetic or limb peak differs");
    std::printf("Q54 registry phase=%u site=%s held_limbs=%zu keys_before=%zu keys_after=%zu "
                "read_bytes=%llu reload_bytes=%llu births=%zu limb_births=%zu peak_limb_bytes=%zu import_slot_bytes=%zu "
                "peak_nonlimb_bytes=%zu rms_audit_bytes=%zu arithmetic_upper_bytes=%zu measured_peak_bytes=%zu\n",
                phase, site, held, before, after, static_cast<unsigned long long>(io[0]),
                static_cast<unsigned long long>(io[1]), step.births, step.limb_births, limb_bytes,
                io[0] ? q54_registry_record_bytes : std::size_t{0},
                step.rms_nonlimb_peak_bytes, alloc::persistent_rms_audit_bytes,
                alloc::fixed_bytes + step.rms_nonlimb_peak_bytes + alloc::persistent_rms_audit_bytes, step.peak);
    require(std::fflush(stdout) == 0, "Q54 registry row flush failed");
}

struct Q54RegistryAllocationProbe {
    const CryptoContext<DCRTPoly>& context;
    const std::string& epoch;
    WeakOwnerWitness<AutomorphismKeys> map_witness;

    static void run(const CryptoContext<DCRTPoly>& context);

    static std::array<uint64_t, 2> counters(const ContinuationKeys& keys) {
        return {keys.spool_.read_bytes(), keys.spool_.reload_bytes()};
    }

    static std::array<uint64_t, 2> delta(const ContinuationKeys& keys, std::array<uint64_t, 2> before) {
        const auto [reads, reloads] = counters(keys);
        require(reads >= before[0] && reloads >= before[1], "Q54 registry counters moved backwards");
        return {reads - before[0], reloads - before[1]};
    }

    Q54RegistryInventory observe(const ContinuationKeys& keys, const std::set<uint32_t>& desired) const {
        require(keys.context_ == context && keys.tag() == epoch && keys.installed_ == desired &&
                    !keys.calls_ && !keys.post_mlp_phases_ && !keys.replacement_failed_,
                "Q54 registry context, epoch or installed IDs differ");
        const auto& mult = Context::GetAllEvalMultKeys();
        const auto& rotations = Context::GetAllEvalAutomorphismKeys();
        const auto relin = desired.count(0);
        const auto rotation_count = desired.size() - relin;
        require(mult.size() == relin && rotations.size() == (rotation_count != 0) && keys.rotations_ &&
                    keys.rotations_->size() == rotation_count,
                "Q54 registry shape differs");
        require(map_witness.matches(keys.rotations_, rotation_count ? 2 : 1),
                "Q54 registry stable map owner differs");
        if (rotation_count) {
            const auto found = rotations.find(epoch);
            require(found != rotations.end() && map_witness.matches(found->second, 2),
                    "Q54 registry does not own the stable rotation map");
        }

        Q54RegistryInventory observed{};
        std::size_t next = 0, attention_witnesses = 0;
        for (const auto id : desired) {
            const auto& key = id == 0 ? relin_key(mult) : keys.rotations_->at(id);
            require(key && key.use_count() == 1, "Q54 registry key is not solely owned");
            require(key->GetCryptoContext() == context && key->GetKeyTag() == epoch,
                    "Q54 registry key context or tag differs");
            if (id == 0) {
                require(keys.loaded_relin_.matches(key, 1), "Q54 registry relin load identity differs");
            } else if (id == 625 || id == 61313 || id == 139009 || id == 162817 || id == 63489) {
                require(keys.loaded_attention_rotations_.at(id).matches(key, 1),
                        "Q54 registry rotation load identity differs");
                ++attention_witnesses;
            }
            observed.at(next++) = {id, key.get(), key, q54_rms_key_ids(key)};
            check_markers(key->GetAVector(), id, 0);
            check_markers(key->GetBVector(), id, q54_rms_key_limbs / 2);
        }
        require(keys.loaded_attention_rotations_.size() == attention_witnesses,
                "Q54 registry load witnesses differ");
        return observed;
    }

    template <class Registry>
    const EvalKey<DCRTPoly>& relin_key(const Registry& mult) const {
        const auto it = mult.find(epoch);
        require(it != mult.end() && it->second.size() == 1, "Q54 registry relin entry differs");
        return it->second.front();
    }

    static void check_markers(const std::vector<DCRTPoly>& digits, uint32_t id, std::size_t offset) {
        constexpr auto towers = q54_rms_key_limbs / 4;
        require(digits.size() == 2, "Q54 registry key digit count differs");
        for (const auto& digit : digits) {
            require(digit.GetFormat() == Format::EVALUATION && digit.GetNumOfElements() == towers,
                    "Q54 registry key digit shape differs");
            for (const auto& limb : digit.GetAllElements()) {
                require(limb[0].ConvertToInt() == q54_registry_marker(id, offset++) &&
                            limb[composed_ring - 1].ConvertToInt() == 0,
                        "Q54 registry loaded the wrong marked key data");
            }
        }
    }

    template <class Check>
    static void refuses(const char* diagnostic, Check check) {
        try {
            check();
        } catch (const std::exception& error) {
            require(std::string_view(error.what()) == diagnostic, "Q54 registry control refused at wrong boundary");
            return;
        }
        require(false, "Q54 registry accepted a negative control");
    }

    void early_controls(ContinuationKeys& keys, const std::set<uint32_t>& desired, const Q54RegistryInventory& before) {
        alloc::start_step(alloc::Phase::stock);
        const auto io = counters(keys);
        refuses("unfinished continuation key stages", [&] { keys.finish(); });
        refuses("continuation evaluation key stage out of order", [&] { keys.enter(KeyStage::Mlp); });
        {
            const auto alias = relin_key(Context::GetAllEvalMultKeys());
            require(alias.use_count() == 2, "Q54 registry key alias control did not add one owner");
            refuses("Q54 registry key is not solely owned", [&] { observe(keys, desired); });
        }
        {
            const auto alias = keys.rotations_;
            require(alias.use_count() == 3, "Q54 registry map alias control did not add one owner");
            refuses("Q54 registry stable map owner differs", [&] { observe(keys, desired); });
        }
        const auto step = alloc::end_step();
        const auto after = observe(keys, desired);
        for (std::size_t i = 0; i < before.size(); ++i)
            require(before[i].matches(after[i]), "Q54 registry negative control changed a key");
        require(!step.limb_births && counters(keys) == io && keys.next_ == 1 &&
                    q54_registry_cover(after, {}, {}) == 0,
                "Q54 registry early finish or owner controls changed state");
        q54_registry_report("early_controls", 0, step, 0, desired.size(), desired.size(), delta(keys, io));

        auto changed = after[0];
        changed.address = after[1].address;
        require(!after[0].matches(changed), "Q54 registry accepted a substituted key address");
        changed = after[0];
        changed.owner = after[1].owner;
        require(!after[0].matches(changed), "Q54 registry accepted a substituted control block");
        changed = after[0];
        changed.limbs[0][0] = after[1].limbs[0][0];
        require(!after[0].matches(changed), "Q54 registry accepted a substituted limb generation");
        constexpr auto at_cap = alloc::scratch_cap - alloc::fixed_bytes - alloc::persistent_rms_audit_bytes;
        require(q54_registry_budget_fits(at_cap) && !q54_registry_budget_fits(at_cap + 1) &&
                    !q54_registry_budget_fits(std::numeric_limits<std::size_t>::max()),
                "Q54 registry scratch cap control differs");
    }
};

void Q54RegistryAllocationProbe::run(const CryptoContext<DCRTPoly>& context) {
    static_assert(two_decode_phases == 3 && static_cast<std::size_t>(KeyStage::Count) == q54_registry_stages.size());
    static_assert(2 * q54_project::gamma_towers == 92 && 4 * q54_project::projected_towers == 176 &&
                  2 * q54_skip_towers == 40);
    require(2 * (3 * q54_block.score_towers() + q54_block.value_towers()) == 306,
            "Q54 registry modeled Attention handoff differs");
    check_q54_modeled_attention_profile(context);
    check_no_keys(context);
    const auto indices = q54_key_indices(context, false);
    require(indices.size() + 1 == q54_registry_pins.size(), "Q54 registry admission count differs");
    for (std::size_t i = 0; i < indices.size(); ++i)
        require(indices[i] == q54_registry_pins[i].id, "Q54 registry admission ID differs");

    const std::set<uint32_t> empty;
    std::array<std::set<uint32_t>, q54_registry_stages.size()> rosters;
    for (std::size_t i = 0; i < rosters.size(); ++i) {
        for (const auto shift : q54_registry_stages[i].shifts) {
            if (shift == q54_registry_no_shift)
                break;
            const auto pin = std::find_if(q54_registry_pins.begin(), q54_registry_pins.end(),
                                          [shift](const auto& entry) { return entry.shift == shift; });
            require(pin != q54_registry_pins.end() && rosters[i].insert(pin->id).second,
                    "Q54 registry oracle roster differs");
        }
    }
    const std::string epoch(q54_registry_epoch);
    Q54RegistryWire source;
    std::istream wire(&source);
    std::optional<ContinuationKeys> keys;
    Q54RegistryAllocationProbe probe{context, epoch, {}};
    std::weak_ptr<AutomorphismKeys> map;
    const auto* previous = &empty;
    constexpr auto written = q54_registry_pins.size() * q54_registry_record_bytes;

    alloc::enable();
    alloc::begin(alloc::Arm::rms);
    alloc::start_step(alloc::Phase::stock);
    keys.emplace(wire, context, indices, 0, epoch);
    pllm::openfhe::require_end_of_key_stream(wire);
    const auto constructed = alloc::end_step();
    probe.map_witness.record(keys->rotations_);
    map = keys->rotations_;
    require(!constructed.limb_births && keys->spool_.written_bytes() == written &&
                q54_registry_io_matches(probe.counters(*keys), {0, 0}) && keys->next_ == 0,
            "Q54 registry ingress counts differ");
    q54_registry_cover(probe.observe(*keys, empty), {}, {});
    q54_registry_report("ingress", 0, constructed, 0, 0, 0, {});

    for (unsigned phase = 0; phase < two_decode_phases; ++phase) {
        const auto phase_before = probe.counters(*keys);
        for (std::size_t ordinal = 0; ordinal < rosters.size(); ++ordinal) {
            const auto& stage = q54_registry_stages[ordinal];
            const auto& desired = rosters[ordinal];
            const auto expected_io = phase ? stage.later_reads_reloads : stage.first_reads_reloads;
            Q54RegistryHeld held;
            Q54RegistryHeldIds held_ids{};
            alloc::start_step(alloc::Phase::stock);
            for (std::size_t i = 0; i < held.size() && stage.towers[i]; ++i) {
                held[i] = synthetic_q54_operand(context, epoch, stage.towers[i]);
                held_ids[i] = q54_endpoint_ids(held[i]);
            }
            const auto prepared = alloc::end_step();
            require(prepared.limb_births == stage.held && q54_registry_budget_fits(prepared.rms_nonlimb_peak_bytes),
                    "Q54 registry held endpoint setup differs");

            const auto before = probe.observe(*keys, *previous);
            require(q54_registry_cover(before, held, held_ids) == stage.held, "Q54 registry wrong held limb count");
            const auto before_io = probe.counters(*keys);
            const auto start = alloc::rms_mark();
            alloc::start_step(alloc::Phase::stock);
            keys->enter(stage.stage);
            const auto step = alloc::end_step();
            const auto end = alloc::event();
            const auto after = probe.observe(*keys, desired);
            const auto io = probe.delta(*keys, before_io);
            require(keys->next_ == phase * rosters.size() + ordinal + 1 &&
                        keys->attention_phase_ == (stage.stage == KeyStage::Attention
                            ? std::optional<unsigned>{phase} : std::nullopt) &&
                        keys->spool_.written_bytes() == written &&
                        q54_registry_io_matches(io, expected_io) && step.limb_births == expected_io[0] * q54_rms_key_limbs,
                    "Q54 registry stage progress, I/O or limb birth count differs");
            require(q54_registry_cover(after, held, held_ids) == stage.held, "Q54 registry lost a held endpoint");
            q54_registry_check_transition(before, after, start, end, expected_io[0],
                                           phase == 0 && stage.stage == KeyStage::Repack);
            q54_registry_report(stage.name, phase, step, stage.held, previous->size(), desired.size(), io);

            if (phase == 0 && stage.stage == KeyStage::Norm) {
                require(!q54_registry_io_matches({io[0], io[1] + q54_registry_record_bytes}, expected_io),
                        "Q54 registry accepted a substituted reload charge");
                probe.early_controls(*keys, desired, after);
            }
            alloc::start_step(alloc::Phase::stock);
            held = {};
            const auto dropped = alloc::end_step();
            require(!dropped.limb_births && q54_registry_budget_fits(dropped.rms_nonlimb_peak_bytes) &&
                        q54_registry_cover(after, {}, {}) == 0,
                    "Q54 registry held endpoint did not retire");
            previous = &desired;
        }
        const auto io = probe.delta(*keys, phase_before);
        require(q54_registry_io_matches(io, phase ? std::array<std::size_t, 2>{10, 10}
                                                  : std::array<std::size_t, 2>{16, 7}),
                "Q54 registry phase I/O differs");
        std::printf("Q54 registry phase=%u total_read_bytes=%llu total_reload_bytes=%llu\n", phase,
                    static_cast<unsigned long long>(io[0]), static_cast<unsigned long long>(io[1]));
    }

    {
        const auto before = probe.observe(*keys, *previous);
        const auto io = probe.counters(*keys);
        const auto start = alloc::rms_mark();
        alloc::start_step(alloc::Phase::stock);
        keys->finish();
        const auto finished = alloc::end_step();
        const auto end = alloc::event();
        const auto after = probe.observe(*keys, empty);
        require(map.use_count() == 1 && !keys->attention_phase_ && !finished.limb_births &&
                    probe.counters(*keys) == io && q54_registry_io_matches(io, {36, 27}) &&
                    keys->spool_.written_bytes() == written && q54_registry_cover(after, {}, {}) == 0,
                "Q54 registry finish left a live key or changed counters");
        q54_registry_check_transition(before, after, start, end, 0, false);
        q54_registry_report("finish", two_decode_phases, finished, 0, previous->size(), 0, {});
    }
    alloc::start_step(alloc::Phase::stock);
    Q54RegistryAllocationProbe::refuses("evaluation key spool seek failed", [&] { keys->spool_.load(0); });
    keys.reset();
    require(map.expired(), "Q54 registry rotation map survived destruction");
    map.reset();
    probe.map_witness.clear();
    const auto destroyed = alloc::end_step();
    require(!destroyed.limb_births && q54_registry_cover({}, {}, {}) == 0, "Q54 registry destruction left live limbs");
    check_no_keys(context);
    q54_registry_report("destruction", two_decode_phases, destroyed, 0, 0, 0, {});
    const auto journal = alloc::rms_lifetimes();
    require(static_cast<std::size_t>(journal.end - journal.begin) ==
                36 * q54_rms_key_limbs + 3 * (92 + 176 + 306 + 40) &&
                std::all_of(journal.begin, journal.end, [](const auto& limb) { return limb.birth < limb.death; }),
            "Q54 registry final journal has extra or unretired generations");
    const auto peak = alloc::seal(alloc::Arm::rms);
    alloc::require_retired(alloc::Arm::rms);
    alloc::disable();
    std::printf("Q54 registry written_bytes=%zu read_bytes=%zu reload_bytes=%zu measured_peak_bytes=%zu\n",
                written, 36 * q54_registry_record_bytes, 27 * q54_registry_record_bytes, peak);
    require(std::fflush(stdout) == 0, "Q54 registry summary flush failed");
}

void check_generated_q54_registry_allocations(const CryptoContext<DCRTPoly>& context) {
    Q54RegistryAllocationProbe::run(context);
}
