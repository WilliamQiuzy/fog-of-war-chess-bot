"""Search-free self-play training of the observation-history policy (a slope test, 2026-11-24).

Actors play whole games with the network alone, through the referee's own rules and the live bot's
encoder; a learner improves the policy with clipped policy-gradient updates.  What differs from the
earlier PPO line (learning/b3): a pool of opponents that includes ones which punish, a critic that
sees the full board during training only, a pull towards the imitation policy instead of a tiny
entropy bonus, and a judge the policy never trains against.
"""
