use std::{sync::mpsc, thread, time::{Duration, Instant}};
use std::path::Path;
use flexaudio::{OutputFormat, SourceKind, StreamConfig, open};
// use hound::{SampleFormat, WavSpec, WavWriter};
use transcribe_rs::{TranscribeOptions, vad::{EnergyVad, SmoothedVad}, whisper_cpp::{WhisperEngine, WhisperInferenceParams}};
use transcribe_rs::transcriber::{Transcriber, VadChunked, VadChunkedConfig};

const MODEL_PATH: &str = "models/ggml-small.en-q8_0.bin";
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
    // let spec = WavSpec {
    //     channels: output.channels,
    //     sample_rate: output.sample_rate,
    //     bits_per_sample: 16,
    //     sample_format: SampleFormat::Int
    // };
    // Live Translation Shii
    let mut engine = WhisperEngine::load(Path::new(MODEL_PATH))?;
    let vad = SmoothedVad::new(Box::new(EnergyVad::new(480, 0.01)), 15, 15, 2);
    let mut chunker = VadChunked::new(
        Box::new(vad),
        VadChunkedConfig {
            min_chunk_secs: 0.5,
            max_chunk_secs: 7.0,
            padding_secs: 0.2,
            smart_split_search_secs: Some(2.0),
            ..Default::default()
        },
        TranscribeOptions {
            language: Some(LANGUAGE.to_string()),
            ..Default::default()
        },
    );
    // let mut writer = WavWriter::create("capture.wav", spec)?;
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let worker = thread::spawn(move || {
        while let Ok(samples) = rx.recv() {
            match chunker.feed(&mut engine, &samples) {
                Ok(results) => {
                    for res in results {
                        let text = res.text.trim();
                        if !text.is_empty() {
                            println!("{text}");
                        }
                    }
                }
                Err(e) => eprintln!("Transcription Error: {e}"),
            }
        }
        if let Ok(full) = chunker.finish(&mut engine) {
            eprintln!("--- Session Transcript ---\n {}", full.text);
        }
    });
    stream.start()?;
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        while let Some(chunk) = stream.poll_chunk() {
            /* println!(
                "frames={} rms={:.4} peak={:.4} len={}",
                chunk.frames,
                chunk.rms,
                chunk.peak,
                chunk.data.len()
            );
            for &sample in &chunk.data {
                writer.write_sample(to_i16(sample))?;
            }*/ 
            if tx.send(chunk.data).is_err() {
                break;
            }
        }
        while let Some(event) = stream.poll_event() {
            eprintln!("stream event: {event:?}");
        }

        std::thread::sleep(Duration::from_millis(20));
    }
    stream.stop();
    while let Some(chunk) = stream.poll_chunk() {
        let _ = tx.send(chunk.data);
    }
    // while let Some(chunk) = stream.poll_chunk() {
    //     for &sample in &chunk.data {
    //         writer.write_sample(to_i16(sample))?;
    //     }
    // }
    // writer.finalize()?;
    // println!("Starting Transcription!");
    // let text = transcribe(Path::new("capture.wav"))?;
    // println!("{text}");
    drop(tx);
    let _  = worker.join();
    Ok(())
}
