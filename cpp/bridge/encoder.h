#pragma once
// Bridge card-play feature encoder implementing cardbot::Encoder (cardbot/env.h).
//
// All card and suit features use canonical suit numbering (canonSuit: trump -> 0,
// plain suits -> 1..3; NT -> 0..3), making the representation 100% equivariant under
// plain-suit permutations (3! = 6x for Suit, 4! = 24x for NT).

#include "bridge/card.h"
#include "bridge/deal.h"
#include "bridge/deal_gen.h"

#include <random>

namespace bridge {

inline constexpr int kBridgeStateDim = 570;
inline constexpr int kBridgeAucStateDim = 585;  // 570 + 15 canonical bidinfo floats (hcp[3] + shp[3*4])
inline constexpr int kBridgeRichStateDim = 629; // 585 + 44 canonical raw-auction summary floats
inline constexpr int kBridgePlyDim = 66;
inline constexpr int kBridgeRichPlyDim = 78;    // 66 play-ply dims + 12 auction-call token dims
inline constexpr int kBridgeMaxPlies = 52;
inline constexpr int kBridgeRichMaxAuc = 32;    // up to 32 auction calls prepended before play plies
inline constexpr int kBridgeRichMaxPlies = kBridgeRichMaxAuc + kBridgeMaxPlies;  // 84
inline constexpr int kBridgeActionDim = 76;
inline constexpr int kBridgeMaxLegal = 13;
inline constexpr int kBridgePolicyDim = 52;

/** Encodes observer's public+private state and play history; returns n_plies written. */
int encodeBridgeState(const BridgeGame& g, int seat, float* state, float* history);

/** Encodes 585-dim state = 570-dim base + 15 canonical-suit BEN bidinfo features; returns n_plies. */
int encodeBridgeAucState(const BridgeGame& g, int seat, float* state, float* history);

/**
 * Encodes 629-dim state (585 + 44 canonicalized raw-auction summary features) and, when
 * `history != nullptr`, writes a unified chronological 78-dim sequence of
 * [auction_calls (up to 32) ..., play_plies (0..52) ...]; returns total sequence length.
 */
int encodeBridgeRichState(const BridgeGame& g, int seat, float* state, float* history);

/** Dispatches 570 / 585 / 629 state (and 66 / 78 history) encoding according to model dimensions. */
inline int encodeBridgeStateForDim(const BridgeGame& g, int seat, int state_dim, float* state, float* history) {
    if (state_dim == kBridgeRichStateDim) return encodeBridgeRichState(g, seat, state, history);
    if (state_dim == kBridgeAucStateDim) return encodeBridgeAucState(g, seat, state, history);
    return encodeBridgeState(g, seat, state, history);
}

/** Encodes one legal action `card` for `seat` at state `g`. */
void encodeBridgeAction(const BridgeGame& g, int seat, int card, float* out);

/**
 * Encodes BeliefNet targets [52] (hidden seat index 0..2, or -1 if visible/played) and
 * exact BridgeSampler marginals [52, 3], both indexed by canonCard(card, strain).
 */
void encodeBridgeBelief(const BridgeGame& g, int seat, std::int8_t* targets, float* marginals);

struct BridgeEncoder {
    static constexpr int kStateDim = kBridgeStateDim;
    static constexpr int kPlyDim = kBridgePlyDim;
    static constexpr int kMaxPlies = kBridgeMaxPlies;
    static constexpr int kActionDim = kBridgeActionDim;
    static constexpr int kMaxLegal = kBridgeMaxLegal;
    static constexpr int kPolicyDim = kBridgePolicyDim;
    static constexpr int kBeliefCards = kCards;
    static constexpr int kBeliefSeats = 3;

    int strain_filter = -1;      // -1 = all, 0 = suit only, 1 = NT only
    float reward_scale = 500.0f; // duplicate score / 500.0f (approx [-2, +2])
    bool tricks_reward = false;  // true: (my_tricks - 6.5) / 6.5 instead of duplicate score

    BridgeGame newGame(std::mt19937_64& rng) const {
        return randomBridgeGame(rng, BridgeGame::PayoffMode::kDuplicateScore, strain_filter);
    }

    /** Learn only at non-forced decisions (> 1 legal card); forced singletons play automatically. */
    bool learns(const BridgeGame& g) const {
        const Mask m = g.legalMask();
        return (m & (m - 1)) != 0;
    }

    int autoAction(const BridgeGame& g, std::mt19937_64&) const {
        return lowestCard(g.legalMask());
    }

    int encode(const BridgeGame& g, int seat, float* state, float* history) const {
        return encodeBridgeState(g, seat, state, history);
    }

    void encodeAction(const BridgeGame& g, int seat, int card, float* out) const {
        encodeBridgeAction(g, seat, card, out);
    }

    int actionSlot(const BridgeGame& g, int /*seat*/, int card) const {
        return canonCard(card, g.contract().strain);
    }

    void encodeBelief(const BridgeGame& g, int seat, std::int8_t* targets, float* marginals) const {
        encodeBridgeBelief(g, seat, targets, marginals);
    }

    float reward(const BridgeGame& g, int team) const {
        if (tricks_reward) {
            return float(g.teamTricks(team) - 6.5) / 6.5f;
        }
        const int ds = g.duplicateScoreDeclarer();
        const int signed_score = (team == g.contract().declarerTeam()) ? ds : -ds;
        // Softly cap extreme 1400+ doubled penalties to keep MSE gradients well-behaved
        const float scaled = float(signed_score) / reward_scale;
        return std::max(-4.0f, std::min(4.0f, scaled));
    }
};

/** Suit-only specialist encoder (trump always canonical suit 0). */
struct BridgeSuitEncoder : BridgeEncoder {
    BridgeSuitEncoder() { strain_filter = 0; }
};

/** No-Trumps specialist encoder (all 4 suits symmetric). */
struct BridgeNtEncoder : BridgeEncoder {
    BridgeNtEncoder() { strain_filter = 1; }
};

/** Auction-aware Suit (Trump) specialist encoder (585-dim, draws BEN-bid Trump deals from globalBenDealPool). */
struct BridgeSuitAucEncoder : BridgeEncoder {
    static constexpr int kStateDim = kBridgeAucStateDim;
    BridgeSuitAucEncoder() { strain_filter = 0; }

    BridgeGame newGame(std::mt19937_64& rng) const {
        if (auto pool = globalBenDealPool(); pool && !pool->deals.empty()) {
            const std::size_t idx = std::size_t(rng() % pool->deals.size());
            return pool->deals[idx].toGame(BridgeGame::PayoffMode::kDuplicateScore);
        }
        return randomBridgeGame(rng, BridgeGame::PayoffMode::kDuplicateScore, 0);
    }

    int encode(const BridgeGame& g, int seat, float* state, float* history) const {
        return encodeBridgeAucState(g, seat, state, history);
    }
};

/** Auction-aware No-Trump (NT) specialist encoder (585-dim, draws BEN-bid NT deals from globalBenDealPool). */
struct BridgeNtAucEncoder : BridgeEncoder {
    static constexpr int kStateDim = kBridgeAucStateDim;
    BridgeNtAucEncoder() { strain_filter = 1; }

    BridgeGame newGame(std::mt19937_64& rng) const {
        if (auto pool = globalBenDealPool(); pool && !pool->deals.empty()) {
            const std::size_t idx = std::size_t(rng() % pool->deals.size());
            return pool->deals[idx].toGame(BridgeGame::PayoffMode::kDuplicateScore);
        }
        return randomBridgeGame(rng, BridgeGame::PayoffMode::kDuplicateScore, 1);
    }

    int encode(const BridgeGame& g, int seat, float* state, float* history) const {
        return encodeBridgeAucState(g, seat, state, history);
    }
};

/** Rich raw-auction Suit specialist encoder (629-dim state, 78-dim [auction..., play...] GRU sequence). */
struct BridgeSuitRichEncoder : BridgeSuitAucEncoder {
    static constexpr int kStateDim = kBridgeRichStateDim;
    static constexpr int kPlyDim = kBridgeRichPlyDim;
    static constexpr int kMaxPlies = kBridgeRichMaxPlies;

    int encode(const BridgeGame& g, int seat, float* state, float* history) const {
        return encodeBridgeRichState(g, seat, state, history);
    }
};

/** Rich raw-auction No-Trump specialist encoder (629-dim state, 78-dim [auction..., play...] GRU sequence). */
struct BridgeNtRichEncoder : BridgeNtAucEncoder {
    static constexpr int kStateDim = kBridgeRichStateDim;
    static constexpr int kPlyDim = kBridgeRichPlyDim;
    static constexpr int kMaxPlies = kBridgeRichMaxPlies;

    int encode(const BridgeGame& g, int seat, float* state, float* history) const {
        return encodeBridgeRichState(g, seat, state, history);
    }
};

}  // namespace bridge
