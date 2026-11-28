// dictum-asr: keeps one speech model loaded and transcribes 16 kHz mono audio sent over a pipe.
// Protocol (see src/dictum/asrhelper.py): one JSON ready line, then per request a JSON header
// line {"id":N,"n":SAMPLES,"offset":SECONDS} followed by n little-endian float32 samples; one
// JSON reply line per request. {"ping":1,"id":N} is the keep-warm call.
// stdout carries protocol lines only. stderr lines start "dictum-asr:" and hold status and
// timings, never transcript text. Closing stdin ends the program.
// The model is never downloaded while running: only `--download` touches the network.
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)

func note(_ s: String) {
    FileHandle.standardError.write(Data("dictum-asr: \(s)\n".utf8))
}

func fail(_ s: String, code: Int32) -> Never {
    note(s)
    exit(code)
}

let exitModelMissing: Int32 = 3

struct Options {
    var engine = "parakeet"
    var model = "ultra"
    var locale = ""
    var download = false
}

func parseOptions() -> Options {
    var o = Options()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let a = it.next() {
        switch a {
        case "--engine": o.engine = it.next() ?? o.engine
        case "--model": o.model = it.next() ?? o.model
        case "--locale": o.locale = it.next() ?? o.locale
        case "--download": o.download = true
        case "--offline": break   // always the case while serving; kept so the app can say it
        default: fail("unknown argument \(a)", code: 2)
        }
    }
    return o
}

func send(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj) else { return }
    FileHandle.standardOutput.write(data + Data("\n".utf8))
}

// Blocking reads on stdin (a pipe): a line, or exactly n bytes. nil = the app went away.
final class Input {
    private var buf = [UInt8]()
    private func fill() -> Bool {
        var chunk = [UInt8](repeating: 0, count: 1 << 16)
        let r = read(0, &chunk, chunk.count)
        if r <= 0 { return false }
        buf.append(contentsOf: chunk[0..<r])
        return true
    }
    func line() -> Data? {
        while true {
            if let i = buf.firstIndex(of: 10) {
                let d = Data(buf[0..<i])
                buf.removeSubrange(0...i)
                return d
            }
            if !fill() { return nil }
        }
    }
    func bytes(_ n: Int) -> Data? {
        while buf.count < n { if !fill() { return nil } }
        let d = Data(buf[0..<n])
        buf.removeSubrange(0..<n)
        return d
    }
}

struct Word {
    var w: String
    var s: Double
    var e: Double
}

protocol Engine {
    var name: String { get }
    func transcribe(_ samples: [Float], offset: Double) async throws -> (String, [Word])
}

let opts = parseOptions()
let t0 = Date()
let engine: Engine
switch opts.engine {
case "parakeet":
    engine = await makeFluidEngine(opts)
case "apple":
    engine = await makeAppleEngine(opts)
default:
    fail("unknown engine \(opts.engine)", code: 2)
}
if opts.download {
    note("download done")
    exit(0)
}

let silence = [Float](repeating: 0, count: 8000)
func warm() async {
    _ = try? await engine.transcribe(silence, offset: 0)
}
await warm()
send(["ready": true, "model": engine.name, "load_ms": Int(Date().timeIntervalSince(t0) * 1000)])

let input = Input()
while let head = input.line() {
    guard let h = try? JSONSerialization.jsonObject(with: head) as? [String: Any],
          let id = h["id"] as? Int else { continue }
    let started = Date()
    if h["ping"] != nil {
        await warm()
        send(["id": id, "ms": Int(Date().timeIntervalSince(started) * 1000)])
        continue
    }
    let n = (h["n"] as? Int) ?? 0
    let offset = (h["offset"] as? Double) ?? 0
    guard let raw = input.bytes(n * 4) else { break }
    var samples = [Float](repeating: 0, count: n)
    _ = samples.withUnsafeMutableBytes { raw.copyBytes(to: $0) }
    let minSamples = opts.engine == "apple" ? 1600 : 4800   // FluidAudio rejects under 0.3 s
    if samples.count < minSamples {         // pad short clips, as the Python backends do
        samples += [Float](repeating: 0, count: minSamples - samples.count)
    }
    do {
        let (text, words) = try await engine.transcribe(samples, offset: offset)
        let ms = Int(Date().timeIntervalSince(started) * 1000)
        send(["id": id, "text": text, "ms": ms,
              "words": words.map { ["w": $0.w, "s": $0.s, "e": $0.e] as [String: Any] }])
        note("request \(n) samples, \(words.count) words, \(ms) ms")
    } catch {
        note("request failed (\(type(of: error)))")
        send(["id": id, "text": "", "words": [Any](), "ms": 0, "error": true])
    }
}
