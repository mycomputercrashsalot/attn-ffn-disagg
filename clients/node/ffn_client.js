// reference client for the disagg FFN protocol, in node.
// the wire format is deliberately language-neutral: one json header
// line, then little-endian float32 bytes. any language that can open a
// socket can drive the worker; this file is the proof for javascript.
//
// usage:
//   node ffn_client.js --host 127.0.0.1 --port 8940 --layer 0 \
//       --shape 2,5,32 --input in.f32 --output out.f32
// in.f32 holds the input tensor (row-major, little-endian float32);
// out.f32 receives the worker's output the same way.

const fs = require("fs");
const net = require("net");

function arg(name, fallback) {
  const i = process.argv.indexOf("--" + name);
  return i >= 0 ? process.argv[i + 1] : fallback;
}

const host = arg("host", "127.0.0.1");
const port = parseInt(arg("port", "8940"), 10);
const layer = parseInt(arg("layer", "0"), 10);
const shape = arg("shape", "2,5,32").split(",").map(Number);
const inputPath = arg("input", null);
const outputPath = arg("output", null);

if (!inputPath || !outputPath) {
  console.error("need --input and --output (raw float32 files)");
  process.exit(2);
}

const x = fs.readFileSync(inputPath);
const n = shape.reduce((a, b) => a * b, 1);
if (x.length !== n * 4) {
  console.error(`input is ${x.length} bytes but shape ${shape} needs ` +
                `${n * 4}`);
  process.exit(2);
}

const header = Buffer.from(
  JSON.stringify({ layer: layer, shape: shape }) + "\n");

const sock = net.connect(port, host, () => {
  sock.write(Buffer.concat([header, x]));
});

let buf = Buffer.alloc(0);
sock.on("data", (chunk) => {
  buf = Buffer.concat([buf, chunk]);
  const nl = buf.indexOf(0x0a);
  if (nl < 0) return;
  const hdr = JSON.parse(buf.slice(0, nl).toString());
  if (hdr.error) {
    console.error("worker: " + hdr.error);
    process.exit(1);
  }
  let need = 0;
  for (const s of hdr.tensors) {
    need += s.reduce((a, b) => a * b, 1) * 4;
  }
  if (buf.length - nl - 1 < need) return;
  const body = buf.slice(nl + 1, nl + 1 + need);
  fs.writeFileSync(outputPath, body);
  sock.end();
  console.log(`ok: wrote ${need} bytes for shapes ` +
              JSON.stringify(hdr.tensors));
});

sock.on("error", (e) => {
  console.error("socket: " + e.message);
  process.exit(1);
});
