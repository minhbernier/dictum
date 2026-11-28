// swift-tools-version: 6.0
import PackageDescription

// dictum-asr: the optional speech helper behind [stt] backend = "parakeet-ane" / "apple".
// Built only on request: DICTUM_BUILD_ANE=1 scripts/build-app.sh
//
// FluidAudio is pinned to an exact release tag. Review its diff before bumping it.
// Licence: FluidAudio's code is Apache-2.0 (https://github.com/FluidInference/FluidAudio).
// The model weights it downloads are CC-BY-4.0 (NVIDIA Parakeet TDT v3 / Moondream Parakeet
// Ultra); see src/dictum/vendor/FLUID_SPEECH_NOTICE for the attribution.
// This manifest is the one Xcode 16 reads. Package@swift-6.2.swift (Swift 6.2 and later, Xcode 26)
// adds `traits: []`, which drops FluidAudio's text-to-speech, diarization and NeMo text-normalization
// parts, so the prebuilt NemoTextProcessing binary is never linked (SwiftPM still downloads its archive when it resolves; checked 2026-11-21). Older toolchains
// cannot say that and link it. Keep the two files in step.
let package = Package(
    name: "dictum-asr",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.18.4"),
    ],
    targets: [
        .executableTarget(
            name: "dictum-asr",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")],
            path: "Sources/dictum-asr",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
