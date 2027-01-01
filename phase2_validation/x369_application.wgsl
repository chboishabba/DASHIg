// Shared packed carrier kernel for the Python CPU oracle.
// Layout: (5*2)*3^9 fine sector + (3*2)*3^2 coarse sector.
// The five-sector action and C3 permutation are uniforms; no ten-bank
// geometry is assumed by this shader.

struct Params {
  loop_idx: u32,
  fine_dim: u32,
  coarse_dim: u32,
  total_dim: u32,
  five_shift: u32,
  flip_orientation: u32,
  phase_shift: u32,
};

@group(0) @binding(0) var<storage, read> state_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> state_out: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn read_trit(index: u32) -> i32 {
  let code = (state_in[index / 16u] >> ((index % 16u) * 2u)) & 3u;
  let magnitude = i32(code & 1u);
  let negative = i32((code >> 1u) & 1u);
  return magnitude - 2 * (magnitude & negative);
}

fn encode_trit(value: i32) -> u32 {
  if (value > 0) { return 1u; }
  if (value < 0) { return 3u; }
  return 0u;
}

fn fine_index(sector: u32, orientation: u32, address: u32) -> u32 {
  return ((sector * 2u + orientation) * 19683u) + address;
}

fn coarse_index(phase_sector: u32, dual: u32, address: u32) -> u32 {
  return 196830u + ((phase_sector * 2u + dual) * 9u) + address;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let word = gid.x;
  let base = word * 16u;
  if (base >= params.total_dim) { return; }
  var out_word: u32 = 0u;
  for (var lane: u32 = 0u; lane < 16u; lane = lane + 1u) {
    let index = base + lane;
    if (index >= params.total_dim) { break; }
    var source = index;
    if (index < params.fine_dim) {
      let sector = index / 19683u;
      let address = index % 19683u;
      // Pull is a scatter in the CPU oracle.  This shader gathers the value
      // for an output coordinate, so every action component is inverted.
      let dst_five = sector / 2u;
      let dst_orientation = sector % 2u;
      let dst_address = address;
      let src_five = (dst_five + 5u - (params.five_shift % 5u)) % 5u;
      let src_orientation = dst_orientation ^ (params.flip_orientation & 1u);
      let src_address = select(dst_address, 19682u - dst_address, dst_orientation == 1u);
      source = fine_index(src_five, src_orientation, src_address);
    } else {
      let local = index - params.fine_dim;
      let phase = local / 18u;
      let tail = local % 18u;
      let dual = tail / 9u;
      let address = tail % 9u;
      let src_phase = (phase + 3u - (params.phase_shift % 3u)) % 3u;
      source = coarse_index(src_phase, dual, address);
    }
    let value = read_trit(source);
    out_word = out_word | (encode_trit(value) << (lane * 2u));
  }
  state_out[word] = out_word;
}
