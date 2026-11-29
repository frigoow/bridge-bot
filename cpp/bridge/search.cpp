#include "bridge/search.h"
#include "bridge/dds_solver.h"
#include "bridge/encoder.h"
#include "bridge/endgame.h"
#include "bridge/rule_agent.h"
#include "bridge/sampler.h"
#include "cardbot/policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace bridge {

namespace {

const cardbot::FastPolicyModel* pickFast(const SearchOptions& opt, int strain) {
    if (strain == kNT && opt.nt_fast_policy && opt.nt_fast_policy->loaded()) return opt.nt_fast_policy.get();
    if (strain != kNT && opt.suit_fast_policy && opt.suit_fast_policy->loaded()) return opt.suit_fast_policy.get();
    if (opt.fast_policy && opt.fast_policy->loaded()) return opt.fast_policy.get();
    return nullptr;
}

const cardbot::FastPolicyModel* pickLeadFast(const SearchOptions& opt, int strain, int n_plies) {
    if (n_plies == 0) {
        if (strain == kNT && opt.nt_lead_policy && opt.nt_lead_policy->loaded()) return opt.nt_lead_policy.get();
        if (strain != kNT && opt.suit_lead_policy && opt.suit_lead_policy->loaded()) return opt.suit_lead_policy.get();
    }
    return pickFast(opt, strain);
}

const cardbot::QGruModel* pickQ(const SearchOptions& opt, int strain) {
    if (strain == kNT && opt.nt_q_model && opt.nt_q_model->loaded()) return opt.nt_q_model.get();
    if (strain != kNT && opt.suit_q_model && opt.suit_q_model->loaded()) return opt.suit_q_model.get();
    if (opt.q_model && opt.q_model->loaded()) return opt.q_model.get();
    return nullptr;
}

const cardbot::BeliefModel* pickBelief(const SearchOptions& opt, int strain) {
    if (strain == kNT && opt.nt_belief_model && opt.nt_belief_model->loaded()) return opt.nt_belief_model.get();
    if (strain != kNT && opt.suit_belief_model && opt.suit_belief_model->loaded()) return opt.suit_belief_model.get();
    if (opt.belief_model && opt.belief_model->loaded()) return opt.belief_model.get();
    return nullptr;
}

double pickBeliefTemp(const SearchOptions& opt, int strain) {
    if (strain == kNT && opt.nt_belief_temp > 0.0) return opt.nt_belief_temp;
    if (strain != kNT && opt.suit_belief_temp > 0.0) return opt.suit_belief_temp;
    return opt.belief_temp;
}

int fastPolicyCard(const cardbot::FastPolicyModel& model, const BridgeGame& g) {
    const auto legal = g.legalActions();
    if (legal.size() == 1) return legal[0];
    thread_local std::vector<float> state(kBridgeAucStateDim), logits;
    state.resize(std::size_t(model.stateDim()));
    logits.resize(std::size_t(model.outDim()));
    encodeBridgeStateForDim(g, g.toMove(), model.stateDim(), state.data(), nullptr);
    model.forward(state.data(), logits.data());
    const int strain = g.contract().strain;
    int best = legal[0];
    float best_l = -1e30f;
    for (int c : legal) {
        const float l = logits[std::size_t(canonCard(c, strain))];
        if (l > best_l) {
            best_l = l;
            best = c;
        }
    }
    return best;
}

inline double uniformFromHash(std::uint64_t seed, int ply) {
    std::uint64_t z = seed ^ (static_cast<std::uint64_t>(ply + 1) * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return double(z >> 11) * (1.0 / 9007199254740992.0);
}

inline std::uint64_t worldRolloutSeed(const BridgeGame& wg, std::size_t w_idx) {
    return (wg.hand(0) * 0x9e3779b97f4a7c15ULL) ^ (wg.hand(1) * 0xbf58476d1ce4e5b9ULL) ^
           (wg.hand(2) * 0x94d049bb133111ebULL) ^ static_cast<std::uint64_t>(w_idx + 1);
}

int sampleFastPolicyCard(const cardbot::FastPolicyModel& model, const BridgeGame& g, double rtemp,
                         std::uint64_t world_seed) {
    const auto legal = g.legalActions();
    if (legal.size() == 1) return legal[0];
    const int cur_seat = g.toMove();
    const int strain = g.contract().strain;
    thread_local std::vector<float> state(kBridgeAucStateDim), logits;
    state.resize(std::size_t(model.stateDim()));
    logits.resize(std::size_t(model.outDim()));
    encodeBridgeStateForDim(g, cur_seat, model.stateDim(), state.data(), nullptr);
    model.forward(state.data(), logits.data());

    // Keep highest-logit representative of each touching-equivalent group so sequences aren't overweighted.
    Mask sep_mask = 0;
    for (int s = 0; s < 4; ++s) {
        if (s != cur_seat) sep_mask |= g.hand(s);
    }
    const auto& hist = g.history();
    const int n_plies = g.nPlies();
    for (int p = (n_plies / 4) * 4; p < n_plies; ++p) {
        sep_mask |= bit(int(hist[std::size_t(p)].card));
    }

    int rep_cards[13];
    double rep_logits[13];
    int n_rep = 0;
    int prev_c = kNoCard;
    for (int c : legal) {
        const double l = double(logits[std::size_t(canonCard(c, strain))]);
        bool touching_prev = false;
        if (prev_c != kNoCard && suitOf(prev_c) == suitOf(c)) {
            const Mask between = ((Mask(1) << c) - 1) & ~((Mask(1) << (prev_c + 1)) - 1);
            touching_prev = ((sep_mask & between) == 0);
        }
        if (touching_prev && n_rep > 0) {
            if (l > rep_logits[n_rep - 1]) {
                rep_logits[n_rep - 1] = l;
                rep_cards[n_rep - 1] = c;
            }
        } else {
            rep_cards[n_rep] = c;
            rep_logits[n_rep] = l;
            ++n_rep;
        }
        prev_c = c;
    }
    if (n_rep == 1) return rep_cards[0];

    const double inv_t = 1.0 / std::max(rtemp, 1e-4);
    double mx = rep_logits[0];
    for (int i = 1; i < n_rep; ++i)
        if (rep_logits[i] > mx) mx = rep_logits[i];
    double probs[13];
    double sum = 0.0;
    for (int i = 0; i < n_rep; ++i) {
        const double w = std::exp(std::max(-40.0, (rep_logits[i] - mx) * inv_t));
        probs[i] = w;
        sum += w;
    }
    double u = uniformFromHash(world_seed, n_plies) * sum;
    for (int i = 0; i < n_rep - 1; ++i) {
        u -= probs[i];
        if (u <= 0.0) return rep_cards[i];
    }
    return rep_cards[n_rep - 1];
}

double playOutValue(BridgeGame g, int seat, const cardbot::FastPolicyModel* fast, int endgame_tricks,
                    bool use_dds_endgame, int rbranch = 0, float rtau = 0.4f, bool rbranch_ours = false,
                    double rtemp = 0.0, std::uint64_t world_seed = 0,
                    double alpha = -1e30, double beta = 1e30) {
    const int my_team = g.team(seat);
    const int strain = g.contract().strain;
    while (!g.finished()) {
        if (endgame_tricks > 0 && g.tricksRemaining() <= endgame_tricks) {
            if (use_dds_endgame) {
                const int total_decl = ddsTotalDeclarerTricks(g);
                const bool seat_is_decl = (my_team == g.contract().declarerTeam());
                if (g.payoffMode() == BridgeGame::PayoffMode::kTricks) {
                    const int my_tr = seat_is_decl ? total_decl : (13 - total_decl);
                    return double(my_tr) - 6.5;
                }
                const int ds = contractScore(g.contract(), total_decl);
                return seat_is_decl ? double(ds) : double(-ds);
            } else {
                thread_local cardbot::EndgameSolver<BridgeGame, BridgeEndgameHooks> solver;
                return solver.value(g, seat);
            }
        }
        if (rbranch > 0 && fast != nullptr) {
            const auto legal = g.legalActions();
            if (legal.size() == 1) {
                g.apply(legal[0]);
                continue;
            }
            const int cur_seat = g.toMove();
            thread_local std::vector<float> state(kBridgeAucStateDim), logits;
            state.resize(std::size_t(fast->stateDim()));
            logits.resize(std::size_t(fast->outDim()));
            encodeBridgeStateForDim(g, cur_seat, fast->stateDim(), state.data(), nullptr);
            fast->forward(state.data(), logits.data());

            int best_c = legal[0];
            float best_l = -1e30f;
            for (int c : legal) {
                const float l = logits[std::size_t(canonCard(c, strain))];
                if (l > best_l) {
                    best_l = l;
                    best_c = c;
                }
            }
            const bool is_my_team = (g.team(cur_seat) == my_team);
            if (!rbranch_ours || is_my_team) {
                Mask sep_mask = 0;
                for (int s = 0; s < 4; ++s) {
                    if (s != cur_seat) sep_mask |= g.hand(s);
                }
                const auto& hist = g.history();
                const int n_plies = g.nPlies();
                for (int p = (n_plies / 4) * 4; p < n_plies; ++p) {
                    sep_mask |= bit(int(hist[std::size_t(p)].card));
                }
                auto is_touching = [&](int a, int b) -> bool {
                    if (suitOf(a) != suitOf(b)) return false;
                    const int lo = std::min(a, b);
                    const int hi = std::max(a, b);
                    const Mask between = ((Mask(1) << hi) - 1) & ~((Mask(1) << (lo + 1)) - 1);
                    return (sep_mask & between) == 0;
                };
                int second_c = kNoCard;
                float second_l = -1e30f;
                for (int c : legal) {
                    if (c == best_c || is_touching(c, best_c)) continue;
                    const float l = logits[std::size_t(canonCard(c, strain))];
                    if (l > second_l) {
                        second_l = l;
                        second_c = c;
                    }
                }
                if (second_c != kNoCard && (best_l - second_l) <= rtau) {
                    BridgeGame g1 = g;
                    g1.apply(best_c);
                    const double v1 = playOutValue(std::move(g1), seat, fast, endgame_tricks, use_dds_endgame,
                                                   rbranch - 1, rtau, rbranch_ours, rtemp, world_seed, alpha, beta);
                    if (is_my_team) {
                        if (v1 > alpha) alpha = v1;
                        if (alpha >= beta) return v1;
                    } else {
                        if (v1 < beta) beta = v1;
                        if (alpha >= beta) return v1;
                    }
                    g.apply(second_c);
                    const double v2 = playOutValue(std::move(g), seat, fast, endgame_tricks, use_dds_endgame,
                                                   rbranch - 1, rtau, rbranch_ours, rtemp, world_seed, alpha, beta);
                    return is_my_team ? std::max(v1, v2) : std::min(v1, v2);
                }
            }
            g.apply(best_c);
            continue;
        }
        const int card = fast ? (rtemp > 0.0 ? sampleFastPolicyCard(*fast, g, rtemp, world_seed)
                                             : fastPolicyCard(*fast, g))
                              : ruleCard(g);
        g.apply(card);
    }
    return g.payoff(seat);
}

// Group touching equivalent legal cards: two legal cards c1 < c2 of the same suit
// are strategically equivalent if every rank strictly between them has already been
// played in a completed trick (or is held by `seat` itself). Returns group_id[i]
// (index of the first card in legal belonging to the same group).
std::vector<int> touchingGroups(const BridgeGame& g, int seat, const std::vector<int>& legal) {
    Mask completed_played = 0;
    const int n_done = (g.nPlies() / 4) * 4;
    const auto& hist = g.history();
    for (int p = 0; p < n_done; ++p) {
        completed_played |= bit(int(hist[std::size_t(p)].card));
    }
    const Mask all52 = (Mask(1) << kCards) - 1;
    const Mask other_unplayed = all52 & ~(completed_played | g.hand(seat));

    std::vector<int> group(legal.size(), 0);
    for (std::size_t i = 0; i < legal.size(); ++i) {
        group[i] = int(i);
        if (i == 0) continue;
        const int prev = legal[i - 1];
        const int cur = legal[i];
        if (suitOf(prev) == suitOf(cur)) {
            // Check if any rank strictly between prev and cur is in other_unplayed
            bool sep = false;
            for (int c = prev + 1; c < cur; ++c) {
                if (other_unplayed & bit(c)) {
                    sep = true;
                    break;
                }
            }
            if (!sep) group[i] = group[i - 1];
        }
    }
    return group;
}

struct BridgeWorldSource {
    const BridgeGame& root;
    const BridgeSampler& sampler;
    bool use_belief = false;
    std::array<std::array<double, 3>, kCards> belief_weights{};
    const cardbot::FastPolicyModel* lik_policy = nullptr;
    double lik_weight = 0.0;
    double lik_temp = 1.0;
    const AuctionModel* auc_model = nullptr;
    const AuctionCache* auc_cache = nullptr;
    double auc_lik_weight = 0.0;
    double auc_lik_temp = 1.0;
    int auc_prefilter = 1;

    double count() const { return sampler.count(); }

    std::vector<std::array<Mask, 4>> enumerate(std::uint64_t cap) const {
        return sampler.enumerate(cap);
    }

    std::optional<BridgeGame> replay(const std::array<Mask, 4>& hands) const {
        return root.withRemainingHands(hands);
    }

    std::optional<std::array<Mask, 4>> drawOne(std::mt19937_64& rng) const {
        if (use_belief) return sampler.sampleWeighted(rng, belief_weights);
        return sampler.sample(rng);
    }

    std::optional<std::array<Mask, 4>> draw(std::mt19937_64& rng) const {
        if (auc_prefilter <= 1 || auc_model == nullptr || auc_cache == nullptr || auc_cache->n_calls <= 0) {
            return drawOne(rng);
        }
        // Fast C++ tournament pre-filter: draw K candidate worlds and keep the most auction-consistent one!
        // Preserves 100% world diversity while rejecting auction-inconsistent hands before playouts/DDS.
        std::optional<std::array<Mask, 4>> best_h;
        double best_ll = -1e30;
        const auto& hseats = sampler.hiddenSeats();
        const int nh = sampler.numHiddenSeats();
        for (int k = 0; k < auc_prefilter; ++k) {
            auto h = drawOne(rng);
            if (!h) continue;
            const BridgeGame wg = root.withRemainingHands(*h);
            const double ll = auc_model->logLikelihood(wg.initialHands(), hseats, nh, *auc_cache, auc_lik_temp);
            if (!best_h || ll > best_ll) {
                best_ll = ll;
                best_h = std::move(h);
            }
        }
        return best_h;
    }

    std::optional<std::array<Mask, 4>> drawHard(std::mt19937_64& rng) const {
        return sampler.sample(rng);
    }

    bool playWeighted() const { return lik_policy != nullptr && lik_weight > 0.0 && root.nPlies() > 0; }
    bool aucWeighted() const {
        return auc_model != nullptr && auc_cache != nullptr && auc_lik_weight > 0.0 && auc_cache->n_calls > 0;
    }
    bool weighted() const { return playWeighted() || aucWeighted(); }

    /** Log-likelihood of hidden seats' past bids + non-forced plays in this world. */
    double logWeight(const std::array<Mask, 4>& hands) const {
        if (!weighted()) return 0.0;
        const BridgeGame wg = root.withRemainingHands(hands);
        const auto& hseats = sampler.hiddenSeats();
        const int nh = sampler.numHiddenSeats();
        double total_lw = 0.0;

        if (aucWeighted()) {
            total_lw += auc_lik_weight *
                        auc_model->logLikelihood(wg.initialHands(), hseats, nh, *auc_cache, auc_lik_temp);
        }

        if (playWeighted()) {
            BridgeGame sim(wg.initialHands(), root.contract(), root.payoffMode());
            const auto& hist = root.history();
            const int n_plies = root.nPlies();
            const int strain = root.contract().strain;
            auto is_hidden = [&](int s) {
                for (int k = 0; k < nh; ++k) if (hseats[std::size_t(k)] == s) return true;
                return false;
            };

            thread_local std::vector<float> state(kBridgeAucStateDim), logits;
            state.resize(std::size_t(lik_policy->stateDim()));
            logits.resize(std::size_t(lik_policy->outDim()));
            const double inv_t = 1.0 / std::max(lik_temp, 0.05);
            double ll = 0.0;

            for (int p = 0; p < n_plies; ++p) {
                const int seat = int(hist[std::size_t(p)].seat);
                const int played = int(hist[std::size_t(p)].card);
                if (is_hidden(seat)) {
                    const Mask lm = sim.legalMask();
                    if (lm & (lm - 1)) {
                        encodeBridgeStateForDim(sim, seat, lik_policy->stateDim(), state.data(), nullptr);
                        lik_policy->forward(state.data(), logits.data());
                        double mx = -1e30;
                        for (Mask m = lm; m; m &= m - 1) {
                            const double v = double(logits[std::size_t(canonCard(lowestCard(m), strain))]) * inv_t;
                            if (v > mx) mx = v;
                        }
                        double sum_e = 0.0;
                        for (Mask m = lm; m; m &= m - 1) {
                            const double v = double(logits[std::size_t(canonCard(lowestCard(m), strain))]) * inv_t;
                            sum_e += std::exp(v - mx);
                        }
                        const double vp = double(logits[std::size_t(canonCard(played, strain))]) * inv_t;
                        ll += (vp - mx - std::log(std::max(sum_e, 1e-12)));
                    }
                }
                sim.apply(played);
            }
            total_lw += lik_weight * ll;
        }
        return total_lw;
    }

    bool hasPrior() const { return use_belief; }

    void addLogPrior(const std::array<Mask, 4>& hands, double& lw) const {
        const auto& hseats = sampler.hiddenSeats();
        const int nh = sampler.numHiddenSeats();
        for (int k = 0; k < nh; ++k) {
            const int s = hseats[std::size_t(k)];
            for (Mask m = hands[std::size_t(s)]; m; m &= m - 1) {
                const int c = lowestCard(m);
                lw += std::log(std::max(belief_weights[std::size_t(c)][std::size_t(k)], 1e-6));
            }
        }
    }
};

}  // namespace

SearchResult searchCard(const BridgeGame& g, const SearchOptions& opt, std::mt19937_64& rng) {
    SearchResult out;
    const auto legal = g.legalActions();
    if (legal.empty()) return out;
    if (legal.size() == 1) {
        out.card = out.prior_card = legal[0];
        out.values.push_back({legal[0], 0.0});
        return out;
    }

    const int seat = g.toMove();
    const int strain = g.contract().strain;
    const auto* fast = pickFast(opt, strain);
    const auto* root_fast = pickLeadFast(opt, strain, g.nPlies());
    const auto* qnet = pickQ(opt, strain);
    const auto* bnet = pickBelief(opt, strain);

    // Compute prior move (Q-net if available, else fast policy, else ruleCard)
    std::vector<double> q_vals;
    std::vector<double> fast_probs;
    int prior = legal[0];
    if (root_fast && (opt.policy_blend > 0.0 || !qnet)) {
        thread_local std::vector<float> fstate(kBridgeAucStateDim), flogits;
        fstate.resize(std::size_t(root_fast->stateDim()));
        flogits.resize(std::size_t(root_fast->outDim()));
        encodeBridgeStateForDim(g, seat, root_fast->stateDim(), fstate.data(), nullptr);
        root_fast->forward(fstate.data(), flogits.data());
        fast_probs.resize(legal.size());
        double mx = -1e30;
        std::size_t best_f = 0;
        for (std::size_t k = 0; k < legal.size(); ++k) {
            const double v = double(flogits[std::size_t(canonCard(legal[k], strain))]);
            fast_probs[k] = v;
            if (v > mx) {
                mx = v;
                best_f = k;
            }
        }
        double sum_e = 0.0;
        for (double& v : fast_probs) {
            v = std::exp(std::max(-40.0, v - mx));
            sum_e += v;
        }
        for (double& v : fast_probs) v /= std::max(sum_e, 1e-12);
        if (!qnet) prior = legal[best_f];
    }
    if (qnet) {
        std::vector<float> state(std::size_t(qnet->stateDim()));
        std::vector<float> hist(std::size_t(kBridgeRichMaxPlies) * std::size_t(qnet->plyDim()));
        const int np = encodeBridgeStateForDim(g, seat, qnet->stateDim(), state.data(), hist.data());
        std::vector<float> act(legal.size() * kBridgeActionDim);
        for (std::size_t k = 0; k < legal.size(); ++k) {
            encodeBridgeAction(g, seat, legal[k], act.data() + k * kBridgeActionDim);
        }
        std::vector<float> qf(legal.size());
        qnet->forwardQ(state.data(), hist.data(), np, act.data(), int(legal.size()), qf.data());
        q_vals.resize(legal.size());
        std::size_t best_q = 0;
        for (std::size_t k = 0; k < legal.size(); ++k) {
            q_vals[k] = double(qf[k]);
            if (q_vals[k] > q_vals[best_q]) best_q = k;
        }
        prior = legal[best_q];
    } else if (!fast) {
        prior = ruleCard(g);
    }
    out.prior_card = prior;

    // Build sampler + optional BeliefModel + optional AuctionModel prior & likelihood + FastPolicy play-likelihood
    const Observation obs = g.observe(seat);
    const BridgeSampler sampler(obs);
    const AuctionModel* auc = (opt.auction_model && opt.auction_model->loaded() && g.contract().hasAuction())
                                  ? opt.auction_model.get()
                                  : nullptr;
    AuctionCache auc_cache;
    if (auc && (opt.auc_lik_weight > 0.0 || opt.auc_prior_weight > 0.0 || opt.auc_prefilter > 1)) {
        auc->precompute(g.contract(), auc_cache, opt.auc_card_temp);
    }

    BridgeWorldSource src{g, sampler, false, {}, fast, opt.fast_lik_weight, opt.fast_lik_temp,
                          auc, auc ? &auc_cache : nullptr, opt.auc_lik_weight, opt.auc_lik_temp,
                          opt.auc_prefilter};
    // On ply 0 of a real auctioned deal, let AuctionModel drive the prior cleanly instead of
    // letting a contract-only (no-auction) BeliefNet fight the real auction.
    const bool use_bnet = (bnet && bnet->numCards() == kCards && bnet->numSeats() == 3) &&
                          !(auc && opt.auc_prior_weight > 0.0 && g.nPlies() == 0);
    const bool need_m_raw = use_bnet || (auc && opt.auc_prior_weight > 0.0);
    std::array<std::array<double, 3>, kCards> m_raw{};
    if (need_m_raw) m_raw = sampler.cardMarginals();

    if (use_bnet) {
        std::vector<float> state(std::size_t(bnet->stateDim()));
        std::vector<float> hist(std::size_t(kBridgeRichMaxPlies) * std::size_t(bnet->plyDim()));
        const int np = encodeBridgeStateForDim(g, seat, bnet->stateDim(), state.data(), hist.data());
        std::vector<float> marg_in(kCards * 3, 0.0f);
        for (int c = 0; c < kCards; ++c) {
            const int cc = canonCard(c, strain);
            for (int k = 0; k < 3; ++k) marg_in[std::size_t(cc * 3 + k)] = float(m_raw[std::size_t(c)][std::size_t(k)]);
        }
        std::vector<float> probs(kCards * 3, 0.0f);
        bnet->forwardProbs(state.data(), hist.data(), np, marg_in.data(), probs.data(), float(pickBeliefTemp(opt, strain)));
        for (int c = 0; c < kCards; ++c) {
            const int cc = canonCard(c, strain);
            for (int k = 0; k < 3; ++k) src.belief_weights[std::size_t(c)][std::size_t(k)] = double(probs[std::size_t(cc * 3 + k)]);
        }
        src.use_belief = true;
    }

    if (auc && opt.auc_prior_weight > 0.0) {
        const auto& hseats = sampler.hiddenSeats();
        const int nh = sampler.numHiddenSeats();
        for (int c = 0; c < kCards; ++c) {
            double sum = 0.0;
            for (int k = 0; k < nh; ++k) {
                const double base = src.use_belief ? src.belief_weights[std::size_t(c)][std::size_t(k)]
                                                   : m_raw[std::size_t(c)][std::size_t(k)];
                const int abs_s = hseats[std::size_t(k)];
                const double ap = std::pow(std::max(auc_cache.card_probs[std::size_t(c)][std::size_t(abs_s)], 1e-4),
                                           opt.auc_prior_weight);
                const double w = (m_raw[std::size_t(c)][std::size_t(k)] > 0.0) ? (base * ap) : 0.0;
                src.belief_weights[std::size_t(c)][std::size_t(k)] = w;
                sum += w;
            }
            for (int k = nh; k < 3; ++k) src.belief_weights[std::size_t(c)][std::size_t(k)] = 0.0;
            if (sum > 1e-12) {
                for (int k = 0; k < nh; ++k) src.belief_weights[std::size_t(c)][std::size_t(k)] /= sum;
            } else {
                for (int k = 0; k < nh; ++k) src.belief_weights[std::size_t(c)][std::size_t(k)] = m_raw[std::size_t(c)][std::size_t(k)];
            }
        }
        src.use_belief = true;
    }

    cardbot::WorldOptions wo;
    wo.worlds = std::max(1, opt.worlds);
    wo.pool = std::max(1, opt.pool);
    wo.shuffle = opt.race;
    const auto ws = cardbot::drawWorlds<BridgeGame>(src, wo, rng);

    const bool root_exact = (opt.root_exact_tricks > 0 && g.tricksRemaining() <= opt.root_exact_tricks);
    const std::size_t nw = ws.states.size();
    const bool seat_is_decl = (g.team(seat) == g.contract().declarerTeam());
    const int rem_total = g.tricksRemaining();
    const auto tgroup = (opt.collapse_touching && !root_exact) ? touchingGroups(g, seat, legal)
                                                               : std::vector<int>{};

    auto eval_world = [&](std::size_t w, const std::vector<char>& alive, std::vector<double>& val) {
        if (root_exact && opt.use_dds_endgame) {
            // One DDS SolveBoard call scores ALL legal moves on this world simultaneously!
            const auto scored = ddsSolveMoves(ws.states[w]);
            std::array<double, kCards> by_card{};
            by_card.fill(-1e30);
            for (const auto& ms : scored) {
                const int total_decl = seat_is_decl ? (g.declTricks() + ms.tricks)
                                                    : (g.declTricks() + (rem_total - ms.tricks));
                if (g.payoffMode() == BridgeGame::PayoffMode::kTricks) {
                    const int my_tr = seat_is_decl ? total_decl : (13 - total_decl);
                    by_card[std::size_t(ms.card)] = double(my_tr) - 6.5;
                } else {
                    const int ds = contractScore(g.contract(), total_decl);
                    by_card[std::size_t(ms.card)] = seat_is_decl ? double(ds) : double(-ds);
                }
            }
            if (opt.imp_objective && g.payoffMode() != BridgeGame::PayoffMode::kTricks) {
                double best_ds = -1e30;
                for (std::size_t i = 0; i < legal.size(); ++i)
                    if (by_card[std::size_t(legal[i])] > best_ds) best_ds = by_card[std::size_t(legal[i])];
                for (std::size_t i = 0; i < legal.size(); ++i) {
                    if (!alive[i]) continue;
                    const int loss = int(std::llround(best_ds - by_card[std::size_t(legal[i])]));
                    val[i * nw + w] = -double(impFromDiff(loss)) - 1e-6 * double(rankOf(legal[i]));
                }
                return;
            }
            for (std::size_t i = 0; i < legal.size(); ++i) {
                if (!alive[i]) continue;
                val[i * nw + w] = by_card[std::size_t(legal[i])] - 1e-6 * double(rankOf(legal[i]));
            }
            return;
        }
        const std::uint64_t wseed = worldRolloutSeed(ws.states[w], w);
        if (!tgroup.empty()) {
            std::array<double, kCards> gval{};
            std::array<char, kCards> gdone{};
            for (std::size_t i = 0; i < legal.size(); ++i) {
                if (!alive[i]) continue;
                const int gi = tgroup[i];
                if (!gdone[std::size_t(gi)]) {
                    BridgeGame next = ws.states[w];
                    next.apply(legal[i]);
                    gval[std::size_t(gi)] =
                        playOutValue(std::move(next), seat, fast, opt.endgame_tricks, opt.use_dds_endgame,
                                     opt.rollout_branch, float(opt.rollout_tau), opt.rollout_branch_ours,
                                     opt.rollout_temp, wseed);
                    gdone[std::size_t(gi)] = 1;
                }
                val[i * nw + w] = gval[std::size_t(gi)] - 1e-6 * double(rankOf(legal[i]));
            }
            return;
        }
        for (std::size_t i = 0; i < legal.size(); ++i) {
            if (!alive[i]) continue;
            BridgeGame next = ws.states[w];
            next.apply(legal[i]);
            val[i * nw + w] = playOutValue(std::move(next), seat, fast, opt.endgame_tricks, opt.use_dds_endgame,
                                           opt.rollout_branch, float(opt.rollout_tau), opt.rollout_branch_ours,
                                           opt.rollout_temp, wseed);
        }
    };

    cardbot::QBlend qb;
    const bool use_q = (opt.q_blend > 0.0 && !q_vals.empty());
    const bool use_p = (opt.policy_blend > 0.0 && !fast_probs.empty());
    if (use_q || use_p) {
        const int trick1 = g.trickIndex() + 1;  // 1..13
        double taper = 1.0;
        if (opt.q_taper_trick > 1 && trick1 >= opt.q_taper_trick) {
            taper = 0.0;
        } else if (opt.q_taper_trick > 1) {
            taper = double(opt.q_taper_trick - trick1) / double(opt.q_taper_trick - 1);
        }
        const double wq = use_q ? (opt.q_blend * taper) : 0.0;
        const double wp = use_p ? opt.policy_blend : 0.0;
        const double w_tot = std::min(0.95, wq + wp);
        if (w_tot > 0.0) {
            qb.q.assign(legal.size(), 0.0);
            for (std::size_t i = 0; i < legal.size(); ++i) {
                double acc = 0.0;
                if (wq > 0.0) acc += wq * q_vals[i];
                if (wp > 0.0) acc += wp * fast_probs[i];
                qb.q[i] = acc / w_tot;
            }
            qb.weight = w_tot;
            qb.center = true;
            qb.slope = (g.payoffMode() == BridgeGame::PayoffMode::kTricks)
                           ? 6.5
                           : (opt.imp_objective ? 10.0 : 500.0);
        }
    }

    cardbot::RaceOptions ro;
    ro.race = opt.race && !root_exact;
    ro.race_min = opt.race_min;
    ro.race_step = opt.race_step;
    ro.race_z = opt.race_z;
    ro.z = opt.z;
    ro.margin = opt.margin;
    ro.threads = opt.threads;

    const auto rr = cardbot::raceMoves<int>(legal, ws.weights, ws.enumerated, root_exact, prior, eval_world, qb, ro);
    out.card = rr.move;
    out.overruled = rr.overruled;
    out.worlds = rr.worlds;
    out.values = rr.values;
    return out;
}

SearchResult searchCardOnWorlds(const BridgeGame& g, const std::vector<BridgeGame>& worlds,
                                const std::vector<double>& base_weights, const SearchOptions& opt,
                                bool enumerated) {
    SearchResult out;
    const auto legal = g.legalActions();
    if (legal.empty()) return out;
    if (legal.size() == 1 || worlds.empty()) {
        out.card = out.prior_card = legal[0];
        out.values.push_back({legal[0], 0.0});
        return out;
    }

    const int seat = g.toMove();
    const int strain = g.contract().strain;
    const auto* fast = pickFast(opt, strain);
    const auto* root_fast = pickLeadFast(opt, strain, g.nPlies());
    const auto* qnet = pickQ(opt, strain);

    std::vector<double> q_vals;
    std::vector<double> fast_probs;
    int prior = legal[0];
    if (root_fast && (opt.policy_blend > 0.0 || !qnet)) {
        thread_local std::vector<float> fstate(kBridgeAucStateDim), flogits;
        fstate.resize(std::size_t(root_fast->stateDim()));
        flogits.resize(std::size_t(root_fast->outDim()));
        encodeBridgeStateForDim(g, seat, root_fast->stateDim(), fstate.data(), nullptr);
        root_fast->forward(fstate.data(), flogits.data());
        fast_probs.resize(legal.size());
        double mx = -1e30;
        std::size_t best_f = 0;
        for (std::size_t k = 0; k < legal.size(); ++k) {
            const double v = double(flogits[std::size_t(canonCard(legal[k], strain))]);
            fast_probs[k] = v;
            if (v > mx) { mx = v; best_f = k; }
        }
        double sum_e = 0.0;
        for (double& v : fast_probs) {
            v = std::exp(std::max(-40.0, v - mx));
            sum_e += v;
        }
        for (double& v : fast_probs) v /= std::max(sum_e, 1e-12);
        if (!qnet) prior = legal[best_f];
    }
    if (qnet) {
        std::vector<float> state(std::size_t(qnet->stateDim()));
        std::vector<float> hist(std::size_t(kBridgeRichMaxPlies) * std::size_t(qnet->plyDim()));
        const int np = encodeBridgeStateForDim(g, seat, qnet->stateDim(), state.data(), hist.data());
        std::vector<float> act(legal.size() * kBridgeActionDim);
        for (std::size_t k = 0; k < legal.size(); ++k) {
            encodeBridgeAction(g, seat, legal[k], act.data() + k * kBridgeActionDim);
        }
        std::vector<float> qf(legal.size());
        qnet->forwardQ(state.data(), hist.data(), np, act.data(), int(legal.size()), qf.data());
        q_vals.resize(legal.size());
        std::size_t best_q = 0;
        for (std::size_t k = 0; k < legal.size(); ++k) {
            q_vals[k] = double(qf[k]);
            if (q_vals[k] > q_vals[best_q]) best_q = k;
        }
        prior = legal[best_q];
    } else if (!fast) {
        prior = ruleCard(g);
    }
    out.prior_card = prior;

    const std::size_t nw = worlds.size();
    std::vector<double> wts(nw, 1.0);
    if (base_weights.size() == nw) {
        for (std::size_t i = 0; i < nw; ++i) wts[i] = std::max(base_weights[i], 1e-12);
    }

    // Reweight external auction-filtered worlds by our own FastPolicy Bayesian play-likelihood!
    if (fast && opt.fast_lik_weight > 0.0 && g.nPlies() > 0) {
        const Observation obs = g.observe(seat);
        const BridgeSampler sampler(obs);
        const auto& hseats = sampler.hiddenSeats();
        const int nh = sampler.numHiddenSeats();
        auto is_hidden = [&](int s) {
            for (int k = 0; k < nh; ++k) if (hseats[std::size_t(k)] == s) return true;
            return false;
        };
        const auto& hist = g.history();
        const int n_plies = g.nPlies();
        const double inv_t = 1.0 / std::max(opt.fast_lik_temp, 0.05);
        thread_local std::vector<float> pstate(kBridgeAucStateDim), plogits;
        pstate.resize(std::size_t(fast->stateDim()));
        plogits.resize(std::size_t(fast->outDim()));

        std::vector<double> pll(nw, 0.0);
        double max_ll = -1e30;
        for (std::size_t w = 0; w < nw; ++w) {
            BridgeGame sim(worlds[w].initialHands(), g.contract(), g.payoffMode());
            double ll = 0.0;
            for (int p = 0; p < n_plies; ++p) {
                const int ps = int(hist[std::size_t(p)].seat);
                const int played = int(hist[std::size_t(p)].card);
                if (is_hidden(ps)) {
                    const Mask lm = sim.legalMask();
                    if (lm & (lm - 1)) {
                        encodeBridgeStateForDim(sim, ps, fast->stateDim(), pstate.data(), nullptr);
                        fast->forward(pstate.data(), plogits.data());
                        double mx = -1e30;
                        for (Mask m = lm; m; m &= m - 1) {
                            const double v = double(plogits[std::size_t(canonCard(lowestCard(m), strain))]) * inv_t;
                            if (v > mx) mx = v;
                        }
                        double sum_e = 0.0;
                        for (Mask m = lm; m; m &= m - 1) {
                            const double v = double(plogits[std::size_t(canonCard(lowestCard(m), strain))]) * inv_t;
                            sum_e += std::exp(v - mx);
                        }
                        const double vp = double(plogits[std::size_t(canonCard(played, strain))]) * inv_t;
                        ll += (vp - mx - std::log(std::max(sum_e, 1e-12)));
                    }
                }
                sim.apply(played);
            }
            pll[w] = opt.fast_lik_weight * ll;
            if (pll[w] > max_ll) max_ll = pll[w];
        }
        for (std::size_t w = 0; w < nw; ++w) {
            wts[w] *= std::exp(std::max(-40.0, pll[w] - max_ll));
        }
    }

    const bool root_exact = (opt.root_exact_tricks > 0 && g.tricksRemaining() <= opt.root_exact_tricks);
    const bool seat_is_decl = (g.team(seat) == g.contract().declarerTeam());
    const int rem_total = g.tricksRemaining();
    const auto tgroup = (opt.collapse_touching && !root_exact) ? touchingGroups(g, seat, legal)
                                                               : std::vector<int>{};

    auto eval_world = [&](std::size_t w, const std::vector<char>& alive, std::vector<double>& val) {
        if (root_exact && opt.use_dds_endgame) {
            const auto scored = ddsSolveMoves(worlds[w]);
            std::array<double, kCards> by_card{};
            by_card.fill(-1e30);
            for (const auto& ms : scored) {
                const int total_decl = seat_is_decl ? (g.declTricks() + ms.tricks)
                                                    : (g.declTricks() + (rem_total - ms.tricks));
                if (g.payoffMode() == BridgeGame::PayoffMode::kTricks) {
                    const int my_tr = seat_is_decl ? total_decl : (13 - total_decl);
                    by_card[std::size_t(ms.card)] = double(my_tr) - 6.5;
                } else {
                    const int ds = contractScore(g.contract(), total_decl);
                    by_card[std::size_t(ms.card)] = seat_is_decl ? double(ds) : double(-ds);
                }
            }
            if (opt.imp_objective && g.payoffMode() != BridgeGame::PayoffMode::kTricks) {
                double best_ds = -1e30;
                for (std::size_t i = 0; i < legal.size(); ++i)
                    if (by_card[std::size_t(legal[i])] > best_ds) best_ds = by_card[std::size_t(legal[i])];
                for (std::size_t i = 0; i < legal.size(); ++i) {
                    if (!alive[i]) continue;
                    const int loss = int(std::llround(best_ds - by_card[std::size_t(legal[i])]));
                    val[i * nw + w] = -double(impFromDiff(loss)) - 1e-6 * double(rankOf(legal[i]));
                }
                return;
            }
            for (std::size_t i = 0; i < legal.size(); ++i) {
                if (!alive[i]) continue;
                val[i * nw + w] = by_card[std::size_t(legal[i])] - 1e-6 * double(rankOf(legal[i]));
            }
            return;
        }
        const std::uint64_t wseed = worldRolloutSeed(worlds[w], w);
        if (!tgroup.empty()) {
            std::array<double, kCards> gval{};
            std::array<char, kCards> gdone{};
            for (std::size_t i = 0; i < legal.size(); ++i) {
                if (!alive[i]) continue;
                const int gi = tgroup[i];
                if (!gdone[std::size_t(gi)]) {
                    BridgeGame next = worlds[w];
                    next.apply(legal[i]);
                    gval[std::size_t(gi)] =
                        playOutValue(std::move(next), seat, fast, opt.endgame_tricks, opt.use_dds_endgame,
                                     opt.rollout_branch, float(opt.rollout_tau), opt.rollout_branch_ours,
                                     opt.rollout_temp, wseed);
                    gdone[std::size_t(gi)] = 1;
                }
                val[i * nw + w] = gval[std::size_t(gi)] - 1e-6 * double(rankOf(legal[i]));
            }
            return;
        }
        for (std::size_t i = 0; i < legal.size(); ++i) {
            if (!alive[i]) continue;
            BridgeGame next = worlds[w];
            next.apply(legal[i]);
            val[i * nw + w] = playOutValue(std::move(next), seat, fast, opt.endgame_tricks, opt.use_dds_endgame,
                                           opt.rollout_branch, float(opt.rollout_tau), opt.rollout_branch_ours,
                                           opt.rollout_temp, wseed);
        }
    };

    cardbot::QBlend qb;
    const bool use_q = (opt.q_blend > 0.0 && !q_vals.empty());
    const bool use_p = (opt.policy_blend > 0.0 && !fast_probs.empty());
    if (use_q || use_p) {
        const int trick1 = g.trickIndex() + 1;
        double taper = 1.0;
        if (opt.q_taper_trick > 1 && trick1 >= opt.q_taper_trick) {
            taper = 0.0;
        } else if (opt.q_taper_trick > 1) {
            taper = double(opt.q_taper_trick - trick1) / double(opt.q_taper_trick - 1);
        }
        const double wq = use_q ? (opt.q_blend * taper) : 0.0;
        const double wp = use_p ? opt.policy_blend : 0.0;
        const double w_tot = std::min(0.95, wq + wp);
        if (w_tot > 0.0) {
            qb.q.assign(legal.size(), 0.0);
            for (std::size_t i = 0; i < legal.size(); ++i) {
                double acc = 0.0;
                if (wq > 0.0) acc += wq * q_vals[i];
                if (wp > 0.0) acc += wp * fast_probs[i];
                qb.q[i] = acc / w_tot;
            }
            qb.weight = w_tot;
            qb.center = true;
            qb.slope = (g.payoffMode() == BridgeGame::PayoffMode::kTricks)
                           ? 6.5
                           : (opt.imp_objective ? 10.0 : 500.0);
        }
    }

    cardbot::RaceOptions ro;
    ro.race = opt.race && !root_exact;
    ro.race_min = opt.race_min;
    ro.race_step = opt.race_step;
    ro.race_z = opt.race_z;
    ro.z = opt.z;
    ro.margin = opt.margin;
    ro.threads = opt.threads;

    // When racing on externally ordered worlds (e.g. argsort-ascending by likelihood),
    // permute worlds deterministically so Stage 1 is an unbiased sample of the posterior.
    std::vector<std::size_t> order(nw);
    for (std::size_t i = 0; i < nw; ++i) order[i] = i;
    std::vector<double> rwts = wts;
    if (ro.race && nw > 1) {
        auto h64 = [](std::size_t x) -> std::uint64_t {
            std::uint64_t z = (static_cast<std::uint64_t>(x) + 1ULL) * 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return h64(a) < h64(b); });
        for (std::size_t i = 0; i < nw; ++i) rwts[i] = wts[order[i]];
    }
    auto eval_ordered = [&](std::size_t wi, const std::vector<char>& alive, std::vector<double>& val) {
        if (!ro.race || nw <= 1) {
            eval_world(wi, alive, val);
            return;
        }
        const std::size_t orig = order[wi];
        const std::uint64_t wseed = worldRolloutSeed(worlds[orig], orig);
        if (!tgroup.empty()) {
            std::array<double, kCards> gval{};
            std::array<char, kCards> gdone{};
            for (std::size_t i = 0; i < legal.size(); ++i) {
                if (!alive[i]) continue;
                const int gi = tgroup[i];
                if (!gdone[std::size_t(gi)]) {
                    BridgeGame next = worlds[orig];
                    next.apply(legal[i]);
                    gval[std::size_t(gi)] =
                        playOutValue(std::move(next), seat, fast, opt.endgame_tricks, opt.use_dds_endgame,
                                     opt.rollout_branch, float(opt.rollout_tau), opt.rollout_branch_ours,
                                     opt.rollout_temp, wseed);
                    gdone[std::size_t(gi)] = 1;
                }
                val[i * nw + wi] = gval[std::size_t(gi)] - 1e-6 * double(rankOf(legal[i]));
            }
            return;
        }
        for (std::size_t i = 0; i < legal.size(); ++i) {
            if (!alive[i]) continue;
            BridgeGame next = worlds[orig];
            next.apply(legal[i]);
            val[i * nw + wi] = playOutValue(std::move(next), seat, fast, opt.endgame_tricks, opt.use_dds_endgame,
                                            opt.rollout_branch, float(opt.rollout_tau), opt.rollout_branch_ours,
                                            opt.rollout_temp, wseed);
        }
    };

    const auto rr = cardbot::raceMoves<int>(legal, rwts, enumerated, root_exact, prior, eval_ordered, qb, ro);
    out.card = rr.move;
    out.overruled = rr.overruled;
    out.worlds = rr.worlds;
    out.values = rr.values;
    return out;
}

std::vector<double> scoreWorldsBelief(const BridgeGame& g, const std::vector<BridgeGame>& worlds,
                                      const SearchOptions& opt) {
    const std::size_t nw = worlds.size();
    std::vector<double> ll(nw, 0.0);
    if (nw == 0) return ll;
    const int seat = g.toMove();
    const int strain = g.contract().strain;
    const auto* bnet = pickBelief(opt, strain);
    if (!bnet || bnet->numCards() != kCards || bnet->numSeats() != 3) return ll;

    const Observation obs = g.observe(seat);
    const BridgeSampler sampler(obs);
    const auto& hseats = sampler.hiddenSeats();
    const int nh = sampler.numHiddenSeats();
    if (nh <= 1) return ll;
    const auto m_raw = sampler.cardMarginals();

    std::vector<float> state(std::size_t(bnet->stateDim()));
    std::vector<float> hist(std::size_t(kBridgeRichMaxPlies) * std::size_t(bnet->plyDim()));
    const int np = encodeBridgeStateForDim(g, seat, bnet->stateDim(), state.data(), hist.data());
    std::vector<float> marg_in(kCards * 3, 0.0f);
    for (int c = 0; c < kCards; ++c) {
        const int cc = canonCard(c, strain);
        for (int k = 0; k < 3; ++k) marg_in[std::size_t(cc * 3 + k)] = float(m_raw[std::size_t(c)][std::size_t(k)]);
    }
    std::vector<float> probs(kCards * 3, 0.0f);
    bnet->forwardProbs(state.data(), hist.data(), np, marg_in.data(), probs.data(), float(pickBeliefTemp(opt, strain)));

    // Precompute log P(card c -> hidden slot k) for all 52 cards (uncertain cards only)
    std::array<std::array<double, 3>, kCards> logp{};
    std::array<bool, kCards> uncertain{};
    for (int c = 0; c < kCards; ++c) {
        int n_pos = 0;
        for (int k = 0; k < nh; ++k) {
            if (m_raw[std::size_t(c)][std::size_t(k)] > 0.0) ++n_pos;
        }
        uncertain[std::size_t(c)] = (n_pos >= 2);
        if (uncertain[std::size_t(c)]) {
            const int cc = canonCard(c, strain);
            for (int k = 0; k < nh; ++k) {
                logp[std::size_t(c)][std::size_t(k)] = std::log(std::max(double(probs[std::size_t(cc * 3 + k)]), 1e-4));
            }
        }
    }

    for (std::size_t w = 0; w < nw; ++w) {
        double acc = 0.0;
        for (int k = 0; k < nh; ++k) {
            Mask hm = worlds[w].hand(hseats[std::size_t(k)]);
            for (Mask m = hm; m; m &= m - 1) {
                const int c = lowestCard(m);
                if (uncertain[std::size_t(c)]) acc += logp[std::size_t(c)][std::size_t(k)];
            }
        }
        ll[w] = acc;
    }
    return ll;
}

std::vector<double> scoreWorldsFastLik(const BridgeGame& g, const std::vector<BridgeGame>& worlds,
                                       const SearchOptions& opt) {
    const std::size_t nw = worlds.size();
    std::vector<double> pll(nw, 0.0);
    if (nw == 0 || g.nPlies() == 0) return pll;
    const int seat = g.toMove();
    const int strain = g.contract().strain;
    const auto* fast = pickFast(opt, strain);
    if (!fast) return pll;

    const Observation obs = g.observe(seat);
    const BridgeSampler sampler(obs);
    const auto& hseats = sampler.hiddenSeats();
    const int nh = sampler.numHiddenSeats();
    auto is_hidden = [&](int s) {
        for (int k = 0; k < nh; ++k)
            if (hseats[std::size_t(k)] == s) return true;
        return false;
    };
    const auto& hist = g.history();
    const int n_plies = g.nPlies();
    const double inv_t = 1.0 / std::max(opt.fast_lik_temp, 0.05);
    thread_local std::vector<float> pstate(kBridgeAucStateDim), plogits;

    for (std::size_t w = 0; w < nw; ++w) {
        BridgeGame sim(worlds[w].initialHands(), g.contract(), g.payoffMode());
        double ll = 0.0;
        for (int p = 0; p < n_plies; ++p) {
            const int ps = int(hist[std::size_t(p)].seat);
            const int played = int(hist[std::size_t(p)].card);
            if (is_hidden(ps)) {
                const Mask lm = sim.legalMask();
                if (lm & (lm - 1)) {
                    const auto* pf = (p == 0) ? pickLeadFast(opt, strain, 0) : fast;
                    pstate.resize(std::size_t(pf->stateDim()));
                    plogits.resize(std::size_t(pf->outDim()));
                    encodeBridgeStateForDim(sim, ps, pf->stateDim(), pstate.data(), nullptr);
                    pf->forward(pstate.data(), plogits.data());
                    double mx = -1e30;
                    for (Mask m = lm; m; m &= m - 1) {
                        const double v = double(plogits[std::size_t(canonCard(lowestCard(m), strain))]) * inv_t;
                        if (v > mx) mx = v;
                    }
                    double sum_e = 0.0;
                    for (Mask m = lm; m; m &= m - 1) {
                        const double v = double(plogits[std::size_t(canonCard(lowestCard(m), strain))]) * inv_t;
                        sum_e += std::exp(v - mx);
                    }
                    const double vp = double(plogits[std::size_t(canonCard(played, strain))]) * inv_t;
                    ll += (vp - mx - std::log(std::max(sum_e, 1e-12)));
                }
            }
            sim.apply(played);
        }
        pll[w] = ll;
    }
    return pll;
}

std::vector<BridgeGame> sampleWorldsBelief(const BridgeGame& g, int count, const SearchOptions& opt,
                                           std::uint64_t seed, bool* out_enumerated) {
    if (out_enumerated) *out_enumerated = false;
    const int seat = g.toMove();
    const int strain = g.contract().strain;
    const Observation obs = g.observe(seat);
    const BridgeSampler sampler(obs);
    const int n = std::max(1, count);
    const double tot = sampler.count();
    std::vector<std::array<Mask, 4>> hands;
    if (tot > 0.0 && tot <= double(n)) {
        hands = sampler.enumerate(std::uint64_t(n));
        if (out_enumerated) *out_enumerated = true;
    } else {
        const auto* bnet = pickBelief(opt, strain);
        std::mt19937_64 rng(seed);
        hands.reserve(std::size_t(n));
        if (bnet && bnet->numCards() == kCards && bnet->numSeats() == 3) {
            const auto m_raw = sampler.cardMarginals();
            std::vector<float> state(std::size_t(bnet->stateDim()));
            std::vector<float> hist(std::size_t(kBridgeRichMaxPlies) * std::size_t(bnet->plyDim()));
            const int np = encodeBridgeStateForDim(g, seat, bnet->stateDim(), state.data(), hist.data());
            std::vector<float> marg_in(kCards * 3, 0.0f);
            for (int c = 0; c < kCards; ++c) {
                const int cc = canonCard(c, strain);
                for (int k = 0; k < 3; ++k)
                    marg_in[std::size_t(cc * 3 + k)] = float(m_raw[std::size_t(c)][std::size_t(k)]);
            }
            std::vector<float> probs(kCards * 3, 0.0f);
            bnet->forwardProbs(state.data(), hist.data(), np, marg_in.data(), probs.data(), float(pickBeliefTemp(opt, strain)));
            std::array<std::array<double, 3>, kCards> bw{};
            for (int c = 0; c < kCards; ++c) {
                const int cc = canonCard(c, strain);
                for (int k = 0; k < 3; ++k)
                    bw[std::size_t(c)][std::size_t(k)] = double(probs[std::size_t(cc * 3 + k)]);
            }
            for (int i = 0; i < n; ++i) {
                if (auto h = sampler.sampleWeighted(rng, bw)) hands.push_back(*h);
            }
        } else {
            for (int i = 0; i < n; ++i) {
                if (auto h = sampler.sample(rng)) hands.push_back(*h);
            }
        }
    }
    std::vector<BridgeGame> worlds;
    worlds.reserve(hands.size());
    for (const auto& h : hands) worlds.push_back(g.withRemainingHands(h));
    return worlds;
}

cardbot::Agent<BridgeGame> searchAgent(SearchOptions opt) {
    return [opt = std::move(opt)](const BridgeGame& g, std::mt19937_64& rng) {
        return searchCard(g, opt, rng).card;
    };
}

}  // namespace bridge
