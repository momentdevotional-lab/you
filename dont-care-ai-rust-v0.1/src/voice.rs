//! Hosted OpenAI speech transcription and synthesis for voice conversations.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const TRANSCRIPTION_URL: &str = "https://api.openai.com/v1/audio/transcriptions";
const SPEECH_URL: &str = "https://api.openai.com/v1/audio/speech";
const MAX_AUDIO_BYTES: u64 = 25 * 1024 * 1024;
const MAX_RECORDING_SECONDS: u64 = 30;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpeechFormat {
    Mp3,
    Wav,
}

impl SpeechFormat {
    fn from_path(path: &std::path::Path) -> Result<Self, String> {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some("mp3") => Ok(SpeechFormat::Mp3),
            Some("wav") => Ok(SpeechFormat::Wav),
            _ => Err("speech output path must end in .mp3 or .wav".into()),
        }
    }

    fn api_name(self) -> &'static str {
        match self {
            SpeechFormat::Mp3 => "mp3",
            SpeechFormat::Wav => "wav",
        }
    }
}

static OUTPUT_ID: AtomicU64 = AtomicU64::new(0);

struct PendingOutput {
    temp: std::path::PathBuf,
    destination: std::path::PathBuf,
    committed: bool,
}

impl PendingOutput {
    fn create(destination: &std::path::Path) -> Result<Self, String> {
        if destination.as_os_str().is_empty() {
            return Err("output path must not be empty".into());
        }
        if destination.exists() {
            return Err(format!(
                "refusing to overwrite existing output {}",
                destination.display()
            ));
        }
        if let Some(parent) = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|error| {
                format!("create output directory {}: {error}", parent.display())
            })?;
        }
        let parent = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let name = destination
            .file_name()
            .ok_or_else(|| "output path must include a file name".to_string())?
            .to_string_lossy();
        for _ in 0..8 {
            let id = OUTPUT_ID.fetch_add(1, Ordering::Relaxed);
            let temp = parent.join(format!(".{name}.{}.{}.tmp", std::process::id(), id,));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&temp)
            {
                Ok(_) => {
                    return Ok(PendingOutput {
                        temp,
                        destination: destination.to_path_buf(),
                        committed: false,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(format!(
                        "create temporary output {}: {error}",
                        temp.display()
                    ));
                }
            }
        }
        Err("could not allocate a unique temporary output file".into())
    }

    fn commit(mut self) -> Result<(), String> {
        fs::hard_link(&self.temp, &self.destination)
            .map_err(|error| format!("publish output {}: {error}", self.destination.display()))?;
        self.committed = true;
        fs::remove_file(&self.temp)
            .map_err(|error| format!("remove temporary output {}: {error}", self.temp.display()))
    }
}

impl Drop for PendingOutput {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.temp);
        }
    }
}

fn api_key() -> Result<String, String> {
    let key = env::var("OPENAI_API_KEY")
        .map_err(|_| "voice requires OPENAI_API_KEY in the environment".to_string())?;
    if key.is_empty()
        || key
            .bytes()
            .any(|byte| byte.is_ascii_whitespace() || byte.is_ascii_control())
    {
        return Err("OPENAI_API_KEY contains invalid characters".into());
    }
    Ok(key)
}

pub fn validate_credentials() -> Result<(), String> {
    api_key().map(|_| ())
}

pub fn validate_speech_destination(destination: &std::path::Path) -> Result<(), String> {
    SpeechFormat::from_path(destination)?;
    if destination.exists() {
        return Err(format!(
            "refusing to overwrite existing output {}",
            destination.display()
        ));
    }
    Ok(())
}

pub fn validate_transcript_destination(destination: &std::path::Path) -> Result<(), String> {
    if destination.as_os_str().is_empty() {
        return Err("transcript output path must not be empty".into());
    }
    if destination.exists() {
        return Err(format!(
            "refusing to overwrite existing output {}",
            destination.display()
        ));
    }
    Ok(())
}

pub fn validate_voice(voice: &str) -> Result<(), String> {
    if matches!(
        voice,
        "alloy"
            | "ash"
            | "ballad"
            | "coral"
            | "echo"
            | "fable"
            | "onyx"
            | "nova"
            | "sage"
            | "shimmer"
            | "verse"
            | "marin"
            | "cedar"
    ) {
        Ok(())
    } else {
        Err("unsupported speech voice".into())
    }
}

pub fn transcribe_file(input: &std::path::Path) -> Result<String, String> {
    let metadata = fs::metadata(input)
        .map_err(|error| format!("read audio metadata {}: {error}", input.display()))?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_AUDIO_BYTES {
        return Err("audio input must be a non-empty file no larger than 25 MiB".into());
    }
    let audio = fs::read(input)
        .map_err(|error| format!("read audio input {}: {error}", input.display()))?;
    transcribe_bytes(
        &audio,
        input
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("wav"),
    )
}

pub fn transcribe_bytes(audio: &[u8], extension: &str) -> Result<String, String> {
    if audio.is_empty() || audio.len() as u64 > MAX_AUDIO_BYTES {
        return Err("audio input must be non-empty and no larger than 25 MiB".into());
    }
    let mime = match extension.to_ascii_lowercase().as_str() {
        "wav" => ("wav", "audio/wav"),
        "mp3" => ("mp3", "audio/mpeg"),
        "m4a" => ("m4a", "audio/mp4"),
        "webm" => ("webm", "audio/webm"),
        "ogg" => ("ogg", "audio/ogg"),
        "flac" => ("flac", "audio/flac"),
        _ => return Err("supported audio formats: wav, mp3, m4a, webm, ogg, flac".into()),
    };
    let key = api_key()?;
    let auth_config = crate::openrouter::write_curl_auth_config(&key)?;
    let form_file = format!("file=@-;filename=input.{};type={}", mime.0, mime.1);
    let mut child = Command::new("curl")
        .arg("-sS")
        .arg("--fail-with-body")
        .arg("--max-time")
        .arg("300")
        .arg("-X")
        .arg("POST")
        .arg(TRANSCRIPTION_URL)
        .arg("-F")
        .arg(form_file)
        .arg("-F")
        .arg("model=whisper-1")
        .arg("-F")
        .arg("response_format=text")
        .arg("--config")
        .arg(auth_config.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("start speech transcription request: {error}"))?;
    let write_result = child
        .stdin
        .as_mut()
        .ok_or_else(|| std::io::Error::other("transcription request stdin unavailable"))
        .and_then(|stdin| stdin.write_all(audio));
    if let Err(error) = write_result {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("send audio for transcription: {error}"));
    }
    let response = child
        .wait_with_output()
        .map_err(|error| format!("wait for transcription response: {error}"))?;
    drop(auth_config);
    if !response.status.success() {
        return Err(
            "speech transcription request failed; check OpenAI API access and quota".into(),
        );
    }
    let transcript = String::from_utf8(response.stdout)
        .map_err(|_| "transcription returned invalid UTF-8".to_string())?;
    let transcript = transcript.trim().to_string();
    if transcript.is_empty() {
        return Err("speech transcription returned no text".into());
    }
    Ok(transcript)
}

pub fn speak_to_file(text: &str, destination: &std::path::Path, voice: &str) -> Result<(), String> {
    if text.trim().is_empty() || text.len() > 4_000 {
        return Err("speech text must be between 1 and 4000 bytes".into());
    }
    validate_voice(voice)?;
    validate_speech_destination(destination)?;
    let format = SpeechFormat::from_path(destination)?;
    let key = api_key()?;
    let auth_config = crate::openrouter::write_curl_auth_config(&key)?;
    let pending = PendingOutput::create(destination)?;
    let request = format!(
        "{{\"model\":\"gpt-4o-mini-tts\",\"voice\":\"{}\",\"input\":\"{}\",\"response_format\":\"{}\"}}",
        crate::openrouter::serde_jsonish::escape(voice),
        crate::openrouter::serde_jsonish::escape(text),
        format.api_name(),
    );
    let mut child = Command::new("curl")
        .arg("-sS")
        .arg("--fail-with-body")
        .arg("--max-time")
        .arg("300")
        .arg("-X")
        .arg("POST")
        .arg(SPEECH_URL)
        .arg("-H")
        .arg("Content-Type: application/json")
        .arg("-H")
        .arg(format!("Accept: audio/{}", format.api_name()))
        .arg("--config")
        .arg(auth_config.path())
        .arg("--data-binary")
        .arg("@-")
        .arg("--output")
        .arg(&pending.temp)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("start speech synthesis request: {error}"))?;
    let write_result = child
        .stdin
        .as_mut()
        .ok_or_else(|| std::io::Error::other("speech request stdin unavailable"))
        .and_then(|stdin| stdin.write_all(request.as_bytes()));
    if let Err(error) = write_result {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("send text for speech synthesis: {error}"));
    }
    let status = child
        .wait()
        .map_err(|error| format!("wait for synthesized speech: {error}"))?;
    drop(auth_config);
    if !status.success() {
        return Err("speech synthesis request failed; check OpenAI API access and quota".into());
    }
    let audio = OpenOptions::new()
        .read(true)
        .open(&pending.temp)
        .map_err(|error| format!("open synthesized audio: {error}"))?;
    if audio
        .metadata()
        .map_err(|error| format!("inspect synthesized audio: {error}"))?
        .len()
        == 0
    {
        return Err("speech synthesis returned an empty audio file".into());
    }
    pending.commit()
}

pub fn record_microphone(seconds: u64) -> Result<Vec<u8>, String> {
    if !(1..=MAX_RECORDING_SECONDS).contains(&seconds) {
        return Err(format!(
            "recording duration must be between 1 and {MAX_RECORDING_SECONDS} seconds"
        ));
    }
    let output = Command::new("arecord")
        .arg("-q")
        .arg("-f")
        .arg("S16_LE")
        .arg("-r")
        .arg("16000")
        .arg("-c")
        .arg("1")
        .arg("-d")
        .arg(seconds.to_string())
        .arg("-t")
        .arg("wav")
        .arg("-")
        .output()
        .map_err(|error| {
            format!("could not start microphone recorder (install ALSA arecord): {error}")
        })?;
    if !output.status.success() {
        return Err("microphone recording failed; check ALSA and microphone permissions".into());
    }
    if output.stdout.is_empty() || output.stdout.len() as u64 > MAX_AUDIO_BYTES {
        return Err("microphone returned empty audio or exceeded the upload limit".into());
    }
    Ok(output.stdout)
}

pub fn save_transcript(destination: &std::path::Path, transcript: &str) -> Result<(), String> {
    validate_transcript_destination(destination)?;
    let pending = PendingOutput::create(destination)?;
    let mut file = OpenOptions::new()
        .write(true)
        .open(&pending.temp)
        .map_err(|error| format!("open transcript output: {error}"))?;
    file.write_all(transcript.as_bytes())
        .map_err(|error| format!("write transcript output: {error}"))?;
    file.write_all(b"\n")
        .map_err(|error| format!("finish transcript output: {error}"))?;
    file.flush()
        .map_err(|error| format!("flush transcript output: {error}"))?;
    pending.commit()
}

pub fn capture_transcribe(seconds: u64) -> Result<String, String> {
    let audio = record_microphone(seconds)?;
    transcribe_bytes(&audio, "wav")
}

pub fn play_file(path: &std::path::Path) -> Result<(), String> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("");
    let commands: &[(&str, &[&str])] = match extension {
        "wav" => &[("aplay", &["-q"])],
        "mp3" => &[
            ("ffplay", &["-nodisp", "-autoexit", "-loglevel", "error"]),
            ("mpg123", &["-q"]),
        ],
        _ => return Err("audio playback supports WAV and MP3 files".into()),
    };
    for (program, args) in commands {
        let result = Command::new(program)
            .args(*args)
            .arg(path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        match result {
            Ok(status) if status.success() => return Ok(()),
            Ok(_) => return Err(format!("audio playback failed with {program}")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(format!("start audio playback with {program}: {error}")),
        }
    }
    Err(match extension {
        "wav" => "reply audio saved; install ALSA aplay to play it".into(),
        _ => "reply audio saved; install ffplay or mpg123 to play it".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_output_path(extension: &str) -> std::path::PathBuf {
        let id = OUTPUT_ID.fetch_add(1, Ordering::Relaxed);
        env::temp_dir().join(format!(
            "dcai-voice-test-{}-{id}.{extension}",
            std::process::id()
        ))
    }

    #[test]
    fn speech_format_requires_supported_extension() {
        assert_eq!(
            SpeechFormat::from_path(std::path::Path::new("answer.wav")).unwrap(),
            SpeechFormat::Wav
        );
        assert_eq!(
            SpeechFormat::from_path(std::path::Path::new("answer.mp3")).unwrap(),
            SpeechFormat::Mp3
        );
        assert!(SpeechFormat::from_path(std::path::Path::new("answer.txt")).is_err());
    }

    #[test]
    fn output_commit_is_atomic_and_refuses_overwrite() {
        let output = test_output_path("txt");
        let pending = PendingOutput::create(&output).unwrap();
        fs::write(&pending.temp, "complete").unwrap();
        let temporary = pending.temp.clone();
        pending.commit().unwrap();
        assert_eq!(fs::read_to_string(&output).unwrap(), "complete");
        assert!(!temporary.exists());
        assert!(PendingOutput::create(&output).is_err());
        fs::remove_file(output).unwrap();
    }

    #[test]
    fn unsupported_audio_formats_fail_before_network_access() {
        assert!(transcribe_bytes(b"audio", "exe")
            .unwrap_err()
            .contains("supported audio formats"));
        assert!(speak_to_file("", std::path::Path::new("/tmp/ignored.wav"), "alloy").is_err());
        assert!(speak_to_file(
            "hello there",
            std::path::Path::new("/tmp/ignored.txt"),
            "alloy"
        )
        .is_err());
    }
}
