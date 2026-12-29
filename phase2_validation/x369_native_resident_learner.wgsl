// Fused native-X369 resident learner.
//
// This entrypoint derives the native address inside the learner dispatch:
// packed source seed (M3,D3,0_3) -> cumulative signed-S3 controls -> rank.
// It then emits the address ring and evaluates resident candidates. The
// semantic six-float decoder is intentionally absent from this hot path.
//
// Binding 0: packed carrier state, read_only
// Binding 1: compact candidate rules, read_only (source,destination,sign)
// Binding 2: candidate live/credit words, read_write atomics
// Binding 3: packed source seeds, one u32 per stream
// Binding 4: controls, stream-major [stream * observations + prefix]
// Binding 5: packed target/phase words, stream-major observations
// Binding 6: native address output, one u32 per observation
// Binding 7: metrics/promotion output, read_write atomics
// Binding 8: uniform parameters

struct Params {
  streams: u32,
  observations: u32,
  candidates: u32,
  promotion_slot: u32,
};

@group(0) @binding(0) var<storage, read> carrier: array<u32>;
@group(0) @binding(1) var<storage, read> rules: array<u32>;
@group(0) @binding(2) var<storage, read_write> live: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> seeds: array<u32>;
@group(0) @binding(4) var<storage, read> controls: array<u32>;
@group(0) @binding(5) var<storage, read> target_phase: array<u32>;
@group(0) @binding(6) var<storage, read_write> addresses: array<u32>;
@group(0) @binding(7) var<storage, read_write> metrics: array<atomic<u32>>;
@group(0) @binding(8) var<uniform> params: Params;

fn read_trit(index: u32) -> i32 {
  let code = (carrier[index / 16u] >> ((index % 16u) * 2u)) & 3u;
  let magnitude = i32(code & 1u);
  let negative = i32((code >> 1u) & 1u);
  return magnitude - 2 * (magnitude & negative);
}

fn antipode(address: u32) -> u32 {
  return 19682u - address;
}

// Read a fine coordinate after `pulls` applications of ActionTables. This is
// the exact inverse permutation of CarrierState.pull, evaluated lazily so the
// fused dispatch needs no inter-workgroup barrier or intermediate carrier.
fn read_pulled_fine(sector: u32, orientation: u32, address: u32, pulls: u32) -> i32 {
  var s = sector;
  var o = orientation;
  var a = address;
  for (var step: u32 = 0u; step < pulls; step = step + 1u) {
    s = (s + 4u) % 5u;
    let old_orientation = o ^ 1u;
    a = select(a, antipode(a), o == 1u);
    o = old_orientation;
  }
  return read_trit((s * 2u + o) * 19683u + a);
}

fn trit(seed: u32, lane: u32) -> i32 {
  let code = (seed >> (lane * 2u)) & 3u;
  let magnitude = i32(code & 1u);
  let negative = i32((code >> 1u) & 1u);
  return magnitude - 2 * (magnitude & negative);
}

fn signed_trit(value: i32) -> u32 {
  if (value > 0) { return 1u; }
  if (value < 0) { return 3u; }
  return 0u;
}

fn native_rank(state: array<i32, 9>) -> u32 {
  var rank = 0u;
  var place = 1u;
  for (var lane = 0u; lane < 9u; lane = lane + 1u) {
    rank = rank + u32(state[lane] + 1) * place;
    place = place * 3u;
  }
  return rank;
}

fn apply_control(state: ptr<function, array<i32, 9>, read_write>, control: u32) {
  // GROUP is ordered as (k,b,a): k is the outer index, then reflection,
  // then negation. This is the same order as x369_native_source_address.py.
  let k = control / 4u;
  let reflection = (control / 2u) & 1u;
  let negate = control & 1u;
  var next: array<i32, 9>;
  for (var lane = 0u; lane < 9u; lane = lane + 1u) {
    let triad = lane / 3u;
    let offset = lane % 3u;
    let source_offset = select(offset, 2u - offset, reflection);
    let rotated = (source_offset + k) % 3u;
    let value = (*state)[triad * 3u + rotated];
    next[lane] = select(value, -value, negate == 1u);
  }
  *state = next;
}

fn phase_value(packed: u32) -> i32 {
  let code = (packed >> 2u) & 3u;
  return select(-1, 1, code <= 1u);
}

fn target_value(packed: u32) -> i32 {
  let code = packed & 3u;
  let magnitude = i32(code & 1u);
  let negative = i32((code >> 1u) & 1u);
  return magnitude - 2 * (magnitude & negative);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let candidate = gid.x;
  if (candidate >= params.candidates) { return; }
  let rule_base = candidate * 4u;
  let source = rules[rule_base + 0u] % 19683u;
  let destination = rules[rule_base + 1u] % 19683u;
  let sign_code = rules[rule_base + 2u] & 3u;
  let rule_sign = select(0, select(1, -1, sign_code == 3u), sign_code == 1u);
  var residual = 0u;

  for (var stream = 0u; stream < params.streams; stream = stream + 1u) {
    var native: array<i32, 9>;
    let packed_seed = seeds[stream];
    for (var lane = 0u; lane < 9u; lane = lane + 1u) {
      native[lane] = trit(packed_seed, lane);
    }
    for (var prefix = 0u; prefix < params.observations; prefix = prefix + 1u) {
      let row = stream * params.observations + prefix;
      apply_control(&native, controls[row]);
      let address = native_rank(native);
      if (candidate == 0u) { addresses[row] = address; }

      if (atomicLoad(&live[candidate]) == 0u) { continue; }
      let source_value = read_pulled_fine(0u, 0u, source, prefix + 1u);
      let destination_value = read_pulled_fine(0u, 1u, antipode(destination), prefix + 1u);
      let predicted = clamp(source_value * rule_sign + destination_value * phase_value(target_phase[row]), -1, 1);
      if (predicted != target_value(target_phase[row])) {
        atomicStore(&live[candidate], 0u);
        residual = residual + 1u;
        atomicAdd(&metrics[1], 1u);
      }
    }
  }
  if (atomicLoad(&live[candidate]) != 0u) {
    atomicAdd(&metrics[0], 1u);
    if (atomicLoad(&metrics[0]) == 1u) {
      atomicStore(&metrics[params.promotion_slot], candidate);
    }
  }
  if (residual > 0u) { atomicAdd(&metrics[2], residual); }
}
