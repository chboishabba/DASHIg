// Fused X369 token histogram + resident credit update.
//
// One workgroup owns a token batch. It reduces the token triplets into a
// workgroup histogram, synchronizes, and immediately consumes that histogram
// for the 423-class credit update. The host submits one compute pass and does
// not launch a second histogram pass.

struct Params {
  windows: u32,
  digits: u32,
  rows: u32,
  transitions: u32,
};

@group(0) @binding(0) var<storage, read> tokens: array<u32>;
@group(0) @binding(1) var<storage, read_write> histogram: array<u32>;
@group(0) @binding(2) var<storage, read_write> cumulative: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> loss: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> local_hist: array<atomic<u32>, 396>;

fn bal(value: i32) -> i32 {
  var r = value % 3;
  if (r < 0) { r = r + 3; }
  return r - 1;
}

fn hist_at(site: u32, bin: u32) -> u32 {
  return atomicLoad(&local_hist[site * 36u + bin]);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let lane = lid.x;
  let total_bins = params.digits * 36u;

  for (var i = lane; i < 396u; i = i + 256u) {
    atomicStore(&local_hist[i], 0u);
  }
  workgroupBarrier();

  // Histogram all windows cooperatively. Each window contributes one or two
  // ternary transitions, exactly as the resident token-stream path does.
  for (var window = lane; window < params.windows; window = window + 256u) {
    var x = tokens[window * 3u + 0u];
    var y = tokens[window * 3u + 1u];
    var z = tokens[window * 3u + 2u];
    let has_two = z != 0xffffffffu;
    for (var digit = 0u; digit < params.digits; digit = digit + 1u) {
      let a = x % 3u;
      let b = y % 3u;
      atomicAdd(&local_hist[digit * 36u + 3u * a + b], 1u);
      if (has_two) {
        let c = z % 3u;
        atomicAdd(&local_hist[digit * 36u + 9u + 9u * a + 3u * b + c], 1u);
        z = z / 3u;
      }
      x = x / 3u;
      y = y / 3u;
    }
  }
  workgroupBarrier();

  // Publish the histogram for audit/readback, then consume the same shared
  // values without a second kernel or a host round trip.
  for (var i = lane; i < total_bins; i = i + 256u) {
    histogram[i] = atomicLoad(&local_hist[i]);
  }
  workgroupBarrier();

  let sites = params.digits * params.rows;
  for (var site_index = lane; site_index < sites; site_index = site_index + 256u) {
    let site = site_index / params.rows;
    var q = site_index % params.rows;
    var e: i32;
    var v: i32;
    var j: i32;
    var k: i32;
    var h: i32 = 0;
    var g: i32 = 0;
    if (params.rows == 423u) {
      if (q >= 405u) {
        q = q - 405u;
        e = i32(q % 3u) - 1;
        h = i32((q / 3u) % 3u) - 1;
        g = 2 * i32(q / 9u) - 1;
        v = 0; j = e; k = 0;
      } else {
        v = 0;
        if (q >= 81u) {
          q = q - 81u;
          let block = q / 81u;
          q = q % 81u;
          v = 2 * i32(block % 2u) - 1;
          g = 2 * i32(block / 2u) - 1;
        }
        e = i32(q % 3u) - 1; q = q / 3u;
        j = i32(q % 3u) - 1; q = q / 3u;
        k = i32(q % 3u) - 1; q = q / 3u;
        h = i32(q % 3u) - 1;
      }
    } else {
      e = i32(q % 3u) - 1; q = q / 3u;
      v = i32(q % 3u) - 1; q = q / 3u;
      j = i32(q % 3u) - 1; q = q / 3u;
      k = i32(q % 3u) - 1;
    }

    let base = site * 36u;
    var hits = 0u;
    var future_misses = 0u;
    for (var xx = 0; xx < 3; xx = xx + 1) {
      let yy = bal(e + v * (xx - 1)) + 1;
      hits = hits + atomicLoad(&local_hist[base + u32(3 * xx + yy)]);
      for (var zz = 0; zz < 3; zz = zz + 1) {
        let yy2 = bal(j + k * (xx - 1) + v * (zz - 1)) + 1;
        hits = hits + atomicLoad(&local_hist[base + 9u + u32(9 * xx + 3 * zz + yy2)]);
        if (params.rows == 423u && bal(h + g * (xx - 1)) != zz - 1) {
          for (var target_bin = 0; target_bin < 3; target_bin = target_bin + 1) {
            future_misses = future_misses + atomicLoad(&local_hist[base + 9u + u32(9 * xx + 3 * zz + target_bin)]);
          }
        }
      }
    }
    var transitions = params.transitions;
    if (params.transitions == 0u) {
      for (var bin = 0u; bin < 36u; bin = bin + 1u) {
        transitions = transitions + atomicLoad(&local_hist[base + bin]);
      }
    }
    let delta = transitions - hits + future_misses;
    let next = atomicAdd(&cumulative[site_index], delta) + delta;
    atomicStore(&loss[site_index], next);
  }
}
