use std::{time::{Duration, Instant}};
use flexaudio::{OutputFormat, SourceKind, StreamConfig, open};
use hound::{SampleFormat, WavSpec, WavWriter};
use std::path::Path;
use transcribe_rs::whisper_cpp::{WhisperEngine, WhisperInferenceParams};

const MODEL_PATH: &str = "models/ggml-small.en.bin";
const LANGUAGE: &str = "en";

fn to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
}

fn transcribe(wav_path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let mut engine = WhisperEngine::load(Path::new(MODEL_PATH))?;
    let samples = transcribe_rs::audio::read_wav_samples(wav_path)?;

    let result = engine.transcribe_with(
        &samples,
        &WhisperInferenceParams {
            language: Some(LANGUAGE.to_string()),
            ..Default::default()
        },
    )?;

    Ok(result.text)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = OutputFormat {
        sample_rate: 16_000,
        channels: 1,
    };
    let mut stream = open(StreamConfig {
        kind: SourceKind::SystemLoopback, 
        output: output,
        ..Default::default()
    })?;
    let spec = WavSpec {
        channels: output.channels,
        sample_rate: output.sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int
    };
    let mut writer = WavWriter::create("capture.wav", spec)?;
    stream.start()?;
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        while let Some(chunk) = stream.poll_chunk() {
            /* println!(
                "frames={} rms={:.4} peak={:.4} len={}",
                chunk.frames,
                chunk.rms,
                chunk.peak,
                chunk.data.len()
            ); */
            for &sample in &chunk.data {
                writer.write_sample(to_i16(sample))?;
            }
        }
        while let Some(event) = stream.poll_event() {
            eprintln!("stream event: {event:?}");
        }

        std::thread::sleep(Duration::from_millis(10));
    }
    stream.stop();
    while let Some(chunk) = stream.poll_chunk() {
        for &sample in &chunk.data {
            writer.write_sample(to_i16(sample))?;
        }
    }
    writer.finalize()?;
    let text = transcribe(Path::new("capture.wav"))?;
    println!("{text}");
    Ok(())
}
