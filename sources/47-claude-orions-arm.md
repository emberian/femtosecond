# From `47-claude-orions-arm`

Collected 2026-11-27. See the note in README.md on what is reliable here.

### 6. The Nearbaseline Archailect Femtosecond Emulation Project
Twelve billion humans spend thirteen centuries hand-executing, in additions and multiplications, one femtosecond of a
god's thought, to demonstrate Church-Turing against the claim that archailects are beyond computation.
- Source: https://www.orionsarm.com/eg-article/480d42b427565. "When possible, they showed their work at each step ...
  When they did rely on outside aid, participants would annotate their work and demonstrate that they understood what
  each instruction was for." And: "the involved nearbaselines would themselves become a very, very slow archailect."
- How far: the article works out the sociology (churn of participants, sponsorship, the instruction set filling a gas
  giant's memory) and stops before the result: "preliminary analysis will be complete by 15000 a.t."
- Building it: this is a protocol design problem that now has real tools. A crowd executes a huge computation in
  human-checkable steps; you want a certificate that the whole was done right when workers come and go for centuries.
  That is incrementally verifiable computation with humans as the prover's hands. First hard problem: an instruction
  format a person can execute and a folding scheme can commit to. Made of: a tiny human-executable VM, a transcript
  commitment, a recursive proof over step batches. At the end: a system where ten thousand people (or agents) carry
  out a large inference by hand and anyone can verify the final activation. Run one forward pass of a small language
  model that way and publish the proof.
- Opens: "computation as a civic ritual"; also the cleanest demonstration of what understanding-by-execution does not give you.

---

### 30. Machina Babbagenseii: a human-equivalent mind built of brass, fifty kilometres on a side
- Source: https://www.orionsarm.com/eg-article/47f1ab093f416 (Tony Jones, 2003-11-20). "Babbage's Analytical Engine
  took up a volume of roughly two cubic metres and massed some two thousand kilograms while having a storage capacity
  of some one hundred and seventy thousand bits ... This implies an overall Machina Babbagenseii volume of some ten to
  the fourteenth (1E14) cubic metres - a cube some fifty kilometres on a side".
- How far: scaled by storage and clock rate from one engine. No account of signal propagation by shafts across 50 km,
  of wear, or of power distribution; the article treats it as existence proof for substrate independence.
- Building it: the design, honestly. A mechanical computer's limits are speed of sound in the linkages, friction heat
  and tolerance stack-up; a 50 km cube needs asynchronous logic, mechanical repeaters and error correction in gears.
  First hard problem: fan-out and restoring logic in rigid-body mechanisms. Made of: a rigid-body logic family (there
  are modern ones: Merkle's rotary links, rod logic), a place-and-route tool for them, and a simulator. At the end: a
  mechanical CPU that runs real programs in simulation, with its scaling laws, and a believable size for the big one.
- Opens: mechanical logic is also the radiation-proof, EMP-proof and Venus-surface computing option.

---

### 48. Machina Babbagenseii's cousins: provolved plants and the brain kelp
- Source: "Brain Kelp", https://www.orionsarm.com/eg-article/47e9af91808b2 (Tony Jones, 2005-11-07). "because their
  provolvers knew the limitations of the form they were provolving, the brain of a Brain Kelp is much more efficient,
  both in terms of 'computing cycles per thought' and energy usage, than that of a naturally evolved biont".
- Already in an earlier catalogue (63, as a method); what is new here is the pairing with find 30 and the claim
  itself: a designed slow mind beats an evolved fast one per cycle. The article gives no architecture.
- Building it: a mind designed for a 1 Hz substrate. What cognition looks like when you have hours per thought and
  must make each count: heavy memoisation, no speculative work, communication by slow chemical broadcast. Run a small
  agent under those constraints and see what algorithms survive.
- Opens: the design space of patient computers: plants, glaciers, geology, and deep-space probes on microwatts.
