// Fused resident finite-state learner.
//
// One dispatch performs recurrent carrier evaluation, exact observation
// checking, residual-credit mutation, candidate elimination, and promotion.
// This is a finite quotient/intertwiner learner, not a dense optimizer.
//
// Binding 0: packed carrier state, read_write
// Binding 1: compact candidate rules, read_write
// Binding 2: candidate credit masks, read_write atomics
// Binding 3: observation ring, read_only
// Binding 4: metrics/promotion output, read_write atomics

struct Params {
  observations: u32,
  candidates: u32,
  fine_dim: u32,
  total_dim: u32,
  promotion_slot: u32,
};

@group(0) @binding(0) var<storage, read_write> carrier: array<u32>;
@group(0) @binding(1) var<storage, read_write> rules: array<u32>;
@group(0) @binding(2) var<storage, read_write> credits: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> observations: array<u32>;
@group(0) @binding(4) var<storage, read_write> metrics: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> params: Params;

fn read_trit(index: u32) -> i32 {
  let code = (carrier[index / 16u] >> ((index % 16u) * 2u)) & 3u;
  let magnitude = i32(code & 1u);
  let negative = i32((code >> 1u) & 1u);
  return magnitude - 2 * (magnitude & negative);
}

fn encode_trit(value: i32) -> u32 {
  if (value > 0) { return 1u; }
  if (value < 0) { return 3u; }
  return 0u;
}

fn read_observation(row: u32, lane: u32) -> i32 {
  let packed = observations[row];
  let code = (packed >> (lane * 2u)) & 3u;
  return i32(code & 1u) - 2 * i32((code & 1u) & (code >> 1u));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let candidate = gid.x;
  if (candidate >= params.candidates) { return; }
  let rule_base = candidate * 4u;
  let source = rules[rule_base + 0u] % 19683u;
  let destination = rules[rule_base + 1u] % 19683u;
  let sign = i32(rules[rule_base + 2u] & 3u);
  let word = candidate / 32u;
  let bit = 1u << (candidate % 32u);
  // The host initializes credits to all-live bits for a new acquisition.
  // Subsequent dispatches retain eliminated bits instead of reviving them.
  var alive = (atomicLoad(&credits[word]) & bit) != 0u;
  var residual = 0u;

  for (var row: u32 = 0u; row < params.observations; row = row + 1u) {
    if (!alive) { continue; }
    // The observation ring stores source, target, and phase in three lanes.
    let observed_source = read_observation(row, 0u);
    let target = read_observation(row, 1u);
    let phase = read_observation(row, 2u);
    if (observed_source != i32(source)) { continue; }
    let source_value = read_trit(source);
    let destination_value = read_trit((1u * 19683u) + (19682u - destination));
    let phase_sign = select(-1, 1, phase >= 0);
    let magnitude = sign & 1;
    let negative = (sign >> 1) & 1;
    let rule_sign = magnitude - 2 * (magnitude & negative);
    let predicted = clamp(source_value * rule_sign + destination_value * phase_sign, -1, 1);
    if (predicted != target) {
      alive = false;
      residual = residual + 1u;
      atomicAdd(&metrics[1], 1u);
    }
  }

  if (alive) {
    atomicOr(&credits[word], bit);
    atomicAdd(&metrics[0], 1u);
  } else {
    atomicAnd(&credits[word], ~bit);
  }
  if (residual > 0u) { atomicAdd(&metrics[2], residual); }
}

// Run after main has completed.  Promotion is a separate deterministic
// reduction: an atomic increment cannot decide uniqueness under scheduling.
@compute @workgroup_size(1)
fn finalize_promotion(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x != 0u) { return; }
  var count = 0u;
  var unique = 0u;
  for (var candidate: u32 = 0u; candidate < params.candidates; candidate = candidate + 1u) {
    let word = candidate / 32u;
    let bit = 1u << (candidate % 32u);
    if ((atomicLoad(&credits[word]) & bit) != 0u) {
      count = count + 1u;
      unique = candidate;
    }
  }
  atomicStore(&metrics[params.promotion_slot], select(0xffffffffu, unique, count == 1u));
}
