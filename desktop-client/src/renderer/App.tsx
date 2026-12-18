import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  Activity,
  AlertCircle,
  AudioLines,
  CheckCircle2,
  Circle,
  Clock3,
  Headphones,
  LoaderCircle,
  LogOut,
  Mic,
  MicOff,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import { apiRequest } from "./api";

interface User {
  user_id: string;
  email: string;
  external_processing_consent: boolean;
}

interface Recording {
  recording_id: string;
  title: string;
  status: string;
  created_at: string;
  duration_seconds: number | null;
}

interface Job {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number | null;
  error: { message: string } | null;
}

interface Page<T> {
  items: T[];
}

const formatDuration = (seconds: number): string => {
  const minutes = Math.floor(seconds / 60).toString().padStart(2, "0");
  const remainder = Math.floor(seconds % 60).toString().padStart(2, "0");
  return `${minutes}:${remainder}`;
};

const formatDate = (value: string): string =>
  new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(
    new Date(value),
  );

export default function App() {
  const [token, setToken] = useState<string | null>(null);
  const [user, setUser] = useState<User | null>(null);
  const [isReady, setIsReady] = useState(false);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [createAccount, setCreateAccount] = useState(false);
  const [authBusy, setAuthBusy] = useState(false);
  const [busy, setBusy] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [captureStartedAt, setCaptureStartedAt] = useState<number | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [recordedAudio, setRecordedAudio] = useState<Blob | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [pendingRecordingId, setPendingRecordingId] = useState<string | null>(null);
  const [audioUploaded, setAudioUploaded] = useState(false);
  const [recordings, setRecordings] = useState<Recording[]>([]);
  const [message, setMessage] = useState("");
  const [errorMessage, setErrorMessage] = useState("");
  const [jobProgress, setJobProgress] = useState<number | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioUrlRef = useRef<string | null>(null);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const savedToken = await window.memoDesktop.getSession();
        if (!savedToken) {
          return;
        }
        const account = await apiRequest<User>("/auth/me", { token: savedToken });
        if (active) {
          setToken(savedToken);
          setUser(account);
        }
      } catch (error) {
        let restoreMessage = error instanceof Error ? error.message : "Could not restore your sign-in.";
        try {
          await window.memoDesktop.clearSession();
        } catch (cleanupError) {
          const cleanupMessage = cleanupError instanceof Error ? cleanupError.message : "Could not clear the saved sign-in.";
          restoreMessage = `${restoreMessage} ${cleanupMessage}`;
        }
        if (active) {
          setErrorMessage(restoreMessage);
        }
      } finally {
        if (active) {
          setIsReady(true);
        }
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!token || !user) {
      return;
    }
    void loadRecordings(token);
  }, [token, user]);

  useEffect(() => {
    if (!captureStartedAt) {
      return;
    }
    const timer = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - captureStartedAt) / 1000));
    }, 500);
    return () => window.clearInterval(timer);
  }, [captureStartedAt]);

  useEffect(
    () => () => {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
      }
    },
    [],
  );

  function clearRecordingPreview(): void {
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    setAudioUrl(null);
    setRecordedAudio(null);
  }

  async function loadRecordings(accessToken: string): Promise<void> {
    try {
      const page = await apiRequest<Page<Recording>>("/recordings?page_size=10", { token: accessToken });
      setRecordings(page.items);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not load your recordings.");
    }
  }

  async function handleSignIn(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setErrorMessage("");
    setAuthBusy(true);
    try {
      const result = await apiRequest<{ access_token: string; user: User }>(
        `/auth/${createAccount ? "register" : "login"}`,
        { method: "POST", body: { email, password } },
      );
      await window.memoDesktop.saveSession(result.access_token);
      setToken(result.access_token);
      setUser(result.user);
      setPassword("");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Sign-in failed.");
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleSignOut(): Promise<void> {
    if (!token) {
      return;
    }
    if (recorderRef.current?.state === "recording") {
      recorderRef.current.stop();
    }
    setErrorMessage("");
    try {
      await apiRequest("/auth/logout", { token, method: "POST" });
      await window.memoDesktop.clearSession();
      streamRef.current?.getTracks().forEach((track) => track.stop());
      setToken(null);
      setUser(null);
      setRecordings([]);
      clearRecordingPreview();
      setPendingRecordingId(null);
      setAudioUploaded(false);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Sign-out failed.");
    }
  }

  async function startCapture(): Promise<void> {
    setErrorMessage("");
    setMessage("");
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setErrorMessage("Audio capture is not available on this device.");
      return;
    }
    let stream: MediaStream | undefined;
    try {
      const acquiredStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream = acquiredStream;
      const preferredType = "audio/webm;codecs=opus";
      const recorder = MediaRecorder.isTypeSupported(preferredType)
        ? new MediaRecorder(acquiredStream, { mimeType: preferredType })
        : new MediaRecorder(acquiredStream);
      chunksRef.current = [];
      streamRef.current = acquiredStream;
      recorderRef.current = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };
      recorder.onstop = () => {
        const type = recorder.mimeType || "audio/webm";
        const audio = new Blob(chunksRef.current, { type });
        if (audioUrlRef.current) {
          URL.revokeObjectURL(audioUrlRef.current);
        }
        const previewUrl = URL.createObjectURL(audio);
        audioUrlRef.current = previewUrl;
        setAudioUrl(previewUrl);
        setRecordedAudio(audio);
        setCapturing(false);
        setCaptureStartedAt(null);
        acquiredStream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      };
      recorder.start(1000);
      setElapsedSeconds(0);
      setCaptureStartedAt(Date.now());
      setCapturing(true);
      clearRecordingPreview();
    } catch (error) {
      stream?.getTracks().forEach((track) => track.stop());
      setErrorMessage(error instanceof Error ? error.message : "Microphone access was denied.");
    }
  }

  function stopCapture(): void {
    if (recorderRef.current?.state === "recording") {
      recorderRef.current.stop();
    }
  }

  async function setExternalConsent(enabled: boolean): Promise<void> {
    if (!token || !user) {
      return;
    }
    setErrorMessage("");
    try {
      const updated = await apiRequest<User>("/users/me/consent", {
        token,
        method: "PATCH",
        body: { external_processing_consent: enabled },
      });
      setUser(updated);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not update processing consent.");
    }
  }

  async function uploadRecording(): Promise<void> {
    if (!token || !recordedAudio || !user) {
      return;
    }
    setBusy(true);
    setErrorMessage("");
    setMessage("");
    setJobProgress(null);
    try {
      let recordingId = pendingRecordingId;
      if (!recordingId) {
        const recording = await apiRequest<Recording>("/recordings", {
          token,
          method: "POST",
          body: { title: `Desktop recording · ${new Date().toLocaleString()}`, source_type: "desktop" },
        });
        recordingId = recording.recording_id;
        setPendingRecordingId(recordingId);
      }

      if (!audioUploaded) {
        const form = new FormData();
        const audioFile = new File([recordedAudio], `trivim-${recordingId}.webm`, {
          type: recordedAudio.type || "audio/webm",
        });
        form.append("file", audioFile);
        await apiRequest(`/recordings/${recordingId}/audio`, {
          token,
          method: "PUT",
          body: form,
        });
        setAudioUploaded(true);
        await loadRecordings(token);
      }

      if (user.external_processing_consent) {
        const process = await apiRequest<{ job_id: string }>(`/recordings/${recordingId}/process`, {
          token,
          method: "POST",
          body: { enable_diarization: false },
        });
        await waitForJob(process.job_id);
        setMessage("Recording transcribed and memories added.");
        clearRecordingPreview();
        setPendingRecordingId(null);
        setAudioUploaded(false);
      } else {
        setMessage("Recording uploaded. Enable external AI processing consent to transcribe it.");
      }
      await loadRecordings(token);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "The recording could not be uploaded.");
    } finally {
      setBusy(false);
    }
  }

  async function waitForJob(jobId: string): Promise<void> {
    if (!token) {
      return;
    }
    for (let attempt = 0; attempt < 60; attempt += 1) {
      const job = await apiRequest<Job>(`/jobs/${jobId}`, { token });
      setJobProgress(job.progress);
      if (job.status === "completed") {
        return;
      }
      if (job.status === "failed") {
        throw new Error(job.error?.message ?? "Audio processing failed.");
      }
      await new Promise((resolve) => window.setTimeout(resolve, 1500));
    }
    throw new Error("Processing is taking longer than expected. Check the recording status in Trivim.");
  }

  if (!isReady) {
    return (
      <main className="loading-screen">
        <div className="brand-mark"><AudioLines size={21} /></div>
        <LoaderCircle className="spin" size={18} />
      </main>
    );
  }

  if (!user || !token) {
    return (
      <main className="auth-page">
        <section className="auth-card">
          <div className="brand-lockup">
            <div className="brand-mark"><AudioLines size={21} /></div>
            <span>trivim<span className="brand-period">.</span></span>
          </div>
          <p className="eyebrow">YOUR PERSONAL MEMORY</p>
          <h1>{createAccount ? "Create your account" : "Welcome back"}</h1>
          <p className="auth-subtitle">Sign in to record and organize the moments worth remembering.</p>
          <form onSubmit={handleSignIn} className="auth-form">
            <label>
              Email address
              <input autoComplete="email" type="email" required value={email} onChange={(event) => setEmail(event.target.value)} />
            </label>
            <label>
              Password
              <input
                autoComplete={createAccount ? "new-password" : "current-password"}
                minLength={createAccount ? 12 : undefined}
                type="password"
                required
                value={password}
                onChange={(event) => setPassword(event.target.value)}
              />
              {createAccount && <small>Use at least 12 characters.</small>}
            </label>
            {errorMessage && <p className="inline-error"><AlertCircle size={16} />{errorMessage}</p>}
            <button className="primary-button full-width" disabled={authBusy} type="submit">
              {authBusy ? <LoaderCircle className="spin" size={17} /> : null}
              {authBusy ? "Please wait…" : createAccount ? "Create account" : "Sign in"}
            </button>
          </form>
          <button className="text-button auth-toggle" onClick={() => setCreateAccount(!createAccount)} type="button">
            {createAccount ? "Already have an account? Sign in" : "New to Trivim? Create an account"}
          </button>
          <div className="secure-note"><ShieldCheck size={15} /> Your sign-in is stored encrypted on this device.</div>
        </section>
      </main>
    );
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark"><AudioLines size={21} /></div>
          <span>memo<span className="brand-period">.</span></span>
        </div>
        <div className="workspace-card">
          <div className="avatar">{user.email.slice(0, 1).toUpperCase()}</div>
          <div className="workspace-copy"><strong>Personal space</strong><small>{user.email}</small></div>
        </div>
        <div className="nav-caption">WORKSPACE</div>
        <div className="nav-item active"><Mic size={17} /><span>Record</span><span className="nav-shortcut">⌘ R</span></div>
        <div className="nav-item muted"><Headphones size={17} /><span>My recordings</span><span className="nav-count">{recordings.length}</span></div>
        <div className="sidebar-bottom">
          <div className="privacy-card">
            <div className="privacy-icon"><ShieldCheck size={17} /></div>
            <div><strong>Private by design</strong><small>Audio is only processed with your consent.</small></div>
          </div>
          <button className="signout-button" onClick={() => void handleSignOut()}><LogOut size={16} /> Sign out</button>
          <span className="version-label">Trivim · v1.0</span>
        </div>
      </aside>

      <section className="main-panel">
        <header className="topbar">
          <div><span className="breadcrumb-muted">Workspace</span><span className="breadcrumb-divider">/</span><strong>Record</strong></div>
          <div className="connection-status"><span className="status-dot" /> Connected</div>
        </header>

        <div className="content">
          <div className="welcome-row">
            <div>
              <p className="eyebrow">CAPTURE A MOMENT</p>
              <h1>Everything worth remembering.</h1>
              <p className="page-subtitle">Record a conversation, thought, or idea. Trivim will keep it safe and searchable.</p>
            </div>
            <div className="ambient-icon"><AudioLines size={25} /></div>
          </div>

          <section className="capture-card">
            <div className="capture-heading">
              <div>
                <div className="capture-title-row"><span className={`capture-live-dot ${capturing ? "active" : ""}`} /><h2>{capturing ? "Recording in progress" : recordedAudio ? "Recording ready" : "Start a new recording"}</h2></div>
                <p>{capturing ? "Your audio stays on this device until you choose to upload it." : "Use your microphone to capture audio securely."}</p>
              </div>
              {capturing && <div className="recording-time"><span className="recording-pulse" />{formatDuration(elapsedSeconds)}</div>}
            </div>

            <div className={`waveform ${capturing ? "waveform-active" : ""}`} aria-label={capturing ? "Recording audio" : "Audio waveform"}>
              {Array.from({ length: 48 }, (_, index) => (
                <span key={index} style={{ height: `${capturing ? 18 + ((index * 17 + elapsedSeconds * 11) % 42) : 11 + ((index * 13) % 27)}px` }} />
              ))}
            </div>

            <div className="capture-controls">
              <div className="capture-hint">
                {capturing ? <><Circle size={13} className="hint-recording" /> Microphone is active</> : <><MicOff size={15} /> Microphone is off</>}
              </div>
              {!capturing ? (
                <button className="record-button" onClick={() => void startCapture()} disabled={busy}>
                  <Mic size={17} /> Start recording
                </button>
              ) : (
                <button className="stop-button" onClick={stopCapture}><span /> Stop recording</button>
              )}
            </div>

            {recordedAudio && !capturing && (
              <div className="review-row">
                <audio controls src={audioUrl ?? undefined} />
                {!audioUploaded && <button className="text-button discard-button" onClick={clearRecordingPreview}>Discard</button>}
              </div>
            )}

            {recordedAudio && !capturing && (
              <div className="upload-area">
                <label className="consent-row">
                  <input
                    type="checkbox"
                    checked={user.external_processing_consent}
                    onChange={(event) => void setExternalConsent(event.target.checked)}
                    disabled={busy}
                  />
                  <span className="custom-checkbox"><CheckCircle2 size={13} /></span>
                  <span>Allow external AI processing to transcribe and organize this recording.</span>
                </label>
                <button className="primary-button upload-button" disabled={busy} onClick={() => void uploadRecording()}>
                  {busy ? <LoaderCircle className="spin" size={17} /> : <Upload size={17} />}
                  {busy ? "Uploading and processing…" : audioUploaded ? "Process this recording" : "Upload recording"}
                </button>
              </div>
            )}
            {busy && jobProgress !== null && <div className="progress-track"><span style={{ width: `${Math.min(100, Math.round(jobProgress * 100))}%` }} /></div>}
            {message && <p className="inline-success"><CheckCircle2 size={16} />{message}</p>}
            {errorMessage && user && <p className="inline-error"><AlertCircle size={16} />{errorMessage}</p>}
          </section>

          <section className="recordings-section">
            <div className="section-heading">
              <div><p className="eyebrow">YOUR LIBRARY</p><h2>Recent recordings</h2></div>
              <button className="text-button refresh-button" onClick={() => void loadRecordings(token)}><Activity size={15} /> Refresh</button>
            </div>
            {recordings.length === 0 ? (
              <div className="empty-state"><div><Clock3 size={18} /></div><strong>No recordings yet</strong><span>Your uploaded recordings will show up here.</span></div>
            ) : (
              <div className="recording-list">
                {recordings.map((recording) => (
                  <article className="recording-item" key={recording.recording_id}>
                    <div className="recording-icon"><AudioLines size={17} /></div>
                    <div className="recording-info"><strong>{recording.title}</strong><span>{formatDate(recording.created_at)}</span></div>
                    <span className={`recording-status status-${recording.status}`}>{recording.status.replaceAll("_", " ")}</span>
                    {recording.duration_seconds !== null && <span className="duration-label">{formatDuration(recording.duration_seconds)}</span>}
                  </article>
                ))}
              </div>
            )}
          </section>

          <footer className="footer-note"><Sparkles size={14} /> Your memories, organized automatically. <span>Only you can access your recordings.</span></footer>
        </div>
      </section>
    </main>
  );
}
