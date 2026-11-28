import Foundation
import FluidAudio

// Parakeet on the Neural Engine through FluidAudio (encoder, decoder and joint default to
// .cpuAndNeuralEngine). Never downloads while serving: a missing model exits with code 3.
struct FluidEngine: Engine {
    let name: String
    let manager: AsrManager

    func transcribe(_ samples: [Float], offset: Double) async throws -> (String, [Word]) {
        var state = TdtDecoderState.make(decoderLayers: await manager.decoderLayerCount)
        let result = try await manager.transcribe(samples, decoderState: &state)
        // One word per run of tokens that starts at a SentencePiece space (U+2581) or a space,
        // like live.words_from_tokens. FluidAudio's own word grouping is used when present.
        let words = buildWordTimings(from: result.tokenTimings ?? []).map {
            Word(w: $0.word, s: $0.startTime + offset, e: $0.endTime + offset)
        }
        return (result.text.trimmingCharacters(in: .whitespacesAndNewlines), words)
    }
}

func makeFluidEngine(_ o: Options) async -> Engine {
    let version: AsrModelVersion
    switch o.model {
    case "ultra": version = .ultra
    case "v3": version = .v3
    case "v2": version = .v2
    default: fail("unknown model \(o.model) (ultra, v3 or v2)", code: 2)
    }
    // Never re-download behind the user's back: only --download may fetch models.
    ModelHub.offlineMode = !o.download
    do {
        let dir = AsrModels.defaultCacheDirectory(for: version)
        if o.download {
            note("downloading \(o.model) (one time, from Hugging Face)")
            _ = try await AsrModels.download(version: version)
            return FluidEngine(name: o.model, manager: AsrManager(config: .default))
        }
        guard AsrModels.modelsExist(at: dir, version: version) else {
            fail("model \(o.model) is not downloaded (run: dictum setup-ane)", code: exitModelMissing)
        }
        let models = try await AsrModels.load(from: dir, version: version)
        let manager = AsrManager(config: .default)
        try await manager.loadModels(models)
        return FluidEngine(name: o.model, manager: manager)
    } catch {
        fail("could not load model \(o.model) (\(type(of: error)))", code: 4)
    }
}
