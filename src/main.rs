use std::{time::{Duration, Instant}};
use flexaudio::{OutputFormat, SourceKind, StreamConfig, open};
use hound::{SampleFormat, WavSpec, WavWriter};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = OutputFormat {
        sample_rate: 48_000,
        channels: 2,
    };
    let mut stream = open(StreamConfig {
        kind: SourceKind::SystemLoopback, 
        output: output,
        ..Default::default()
    })?;
    let spec = WavSpec {
        channels: output.channels,
        sample_rate: output.sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float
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
                writer.write_sample(sample)?;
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
            writer.write_sample(sample)?;
        }
    }
    writer.finalize()?;
    Ok(())
}
