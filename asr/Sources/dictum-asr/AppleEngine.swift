import Foundation
import AVFoundation

// SpeechAnalyzer and SpeechTranscriber exist only in the macOS 26 SDK (Swift 6.2). With an older
// Xcode this file compiles to a stub, so the Neural Engine backend still builds without it.
#if compiler(>=6.2)
import Speech

// Apple's own speech engine (SpeechAnalyzer / SpeechTranscriber), macOS 26 and later.
// One locale, no language detection. Final results only: Dictum does its own sliding-window
// agreement. The model is Apple's, installed once by `--download` and never fetched while serving.
@available(macOS 26.0, *)
final class AppleEngine: Engine {
    let name: String
    let locale: Locale

    init(locale: Locale) {
        self.locale = locale
        self.name = "apple:" + locale.identifier
    }

    func transcribe(_ samples: [Float], offset: Double) async throws -> (String, [Word]) {
        let transcriber = SpeechTranscriber(
            locale: locale, transcriptionOptions: [], reportingOptions: [],
            attributeOptions: [.audioTimeRange])
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber]) else {
            throw AppleError.noFormat
        }
        let buffer = try convert(samples, to: format)
        let (stream, continuation) = AsyncStream.makeStream(of: AnalyzerInput.self)
        let results = Task { () -> (String, [Word]) in
            var text = ""
            var words: [Word] = []
            for try await r in transcriber.results {
                text += String(r.text.characters)
                for run in r.text.runs {
                    let piece = String(r.text[run.range].characters)
                    let parts = piece.split(whereSeparator: { $0.isWhitespace }).map(String.init)
                    guard !parts.isEmpty else { continue }
                    let range = run.audioTimeRange
                    let start = range?.start.seconds ?? 0
                    let end = range.map { ($0.start + $0.duration).seconds } ?? start
                    // a run may hold several words: share its time between them in proportion to length
                    let total = Double(parts.reduce(0) { $0 + $1.count })
                    var at = start
                    for p in parts {
                        let share = total > 0 ? (end - start) * Double(p.count) / total : 0
                        words.append(Word(w: p, s: at + offset, e: at + share + offset))
                        at += share
                    }
                }
            }
            return (text.trimmingCharacters(in: .whitespacesAndNewlines), words)
        }
        try await analyzer.start(inputSequence: stream)
        continuation.yield(AnalyzerInput(buffer: buffer))
        continuation.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        return try await results.value
    }

    private func convert(_ samples: [Float], to format: AVAudioFormat) throws -> AVAudioPCMBuffer {
        guard let src = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
              let input = AVAudioPCMBuffer(pcmFormat: src, frameCapacity: AVAudioFrameCount(samples.count)),
              let converter = AVAudioConverter(from: src, to: format) else { throw AppleError.noFormat }
        input.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        let ratio = format.sampleRate / 16000
        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(Double(samples.count) * ratio) + 1024)
        else { throw AppleError.noFormat }
        var fed = false
        var err: NSError?
        converter.convert(to: out, error: &err) { _, status in
            if fed { status.pointee = .endOfStream; return nil }
            fed = true
            status.pointee = .haveData
            return input
        }
        if let err { throw err }
        return out
    }
}

enum AppleError: Error { case noFormat, noLocale }

func makeAppleEngine(_ o: Options) async -> Engine {
    guard #available(macOS 26.0, *) else {
        fail("Apple's speech engine needs macOS 26 or later", code: 5)
    }
    do {
        let wanted = o.locale.isEmpty ? Locale.current : Locale(identifier: o.locale)
        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: wanted) else {
            fail("Apple's speech engine does not support the locale \(wanted.identifier)", code: 5)
        }
        let installed = await SpeechTranscriber.installedLocales.contains { $0.identifier(.bcp47) == locale.identifier(.bcp47) }
        if o.download {
            let t = SpeechTranscriber(locale: locale, transcriptionOptions: [], reportingOptions: [], attributeOptions: [])
            note("downloading Apple's speech model for \(locale.identifier) (one time, from Apple)")
            if let request = try await AssetInventory.assetInstallationRequest(supporting: [t]) {
                try await request.downloadAndInstall()
            }
        } else if !installed {
            fail("Apple's speech model for \(locale.identifier) is not installed (run: dictum setup-ane --apple)",
                 code: exitModelMissing)
        }
        return AppleEngine(locale: locale)
    } catch {
        fail("could not start Apple's speech engine (\(type(of: error)))", code: 4)
    }
}
#else
func makeAppleEngine(_ o: Options) async -> Engine {
    fail("this helper was built without Apple's speech engine (it needs Xcode 26)", code: 5)
}
#endif
