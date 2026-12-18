import { app, BrowserWindow, desktopCapturer, dialog, ipcMain, protocol, safeStorage, session, shell } from "electron";
import { ChildProcess, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { createWriteStream, existsSync, mkdirSync } from "node:fs";
import { readFile, rename, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import { extname, join, resolve, sep } from "node:path";

protocol.registerSchemesAsPrivileged([
  {
    scheme: "memo",
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      corsEnabled: true,
    },
  },
]);

const currentDirectory = __dirname;
const rendererDirectory = resolve(currentDirectory, "../../dist");
const trustedOrigins = new Set(["memo://app", "http://127.0.0.1:5174"]);
const sessionPath = join(app.getPath("userData"), "session.bin");
const secretsPath = join(app.getPath("userData"), "trivim-secrets.json");

let backendProcess: ChildProcess | null = null;
let embeddedApiBaseUrl: string | null = null;

type DeviceSecrets = {
  jwtSecret: string;
  storageEncryptionKey: string;
};

async function ensureDeviceSecrets(): Promise<DeviceSecrets> {
  if (existsSync(secretsPath)) {
    try {
      const rawBuffer = await readFile(secretsPath);
      const rawText = safeStorage.isEncryptionAvailable()
        ? safeStorage.decryptString(rawBuffer)
        : rawBuffer.toString("utf8");
      const parsed = JSON.parse(rawText) as Partial<DeviceSecrets>;
      if (
        typeof parsed.jwtSecret === "string" &&
        parsed.jwtSecret.length >= 32 &&
        typeof parsed.storageEncryptionKey === "string" &&
        parsed.storageEncryptionKey.length >= 32
      ) {
        return {
          jwtSecret: parsed.jwtSecret,
          storageEncryptionKey: parsed.storageEncryptionKey,
        };
      }
    } catch {
      // Regenerate only if corrupted/unreadable
    }
  }

  const generated: DeviceSecrets = {
    jwtSecret: randomBytes(32).toString("hex"),
    storageEncryptionKey: randomBytes(32).toString("hex"),
  };
  const serialized = JSON.stringify(generated);
  const payload = safeStorage.isEncryptionAvailable()
    ? safeStorage.encryptString(serialized)
    : Buffer.from(serialized, "utf8");
  const temporaryPath = `${secretsPath}.tmp`;
  await writeFile(temporaryPath, payload);
  await rename(temporaryPath, secretsPath);
  return generated;
}

function findFreePort(): Promise<number> {
  return new Promise((resolvePort, rejectPort) => {
    const server = createServer();
    server.unref();
    server.on("error", rejectPort);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      if (!address || typeof address === "string") {
        server.close(() => rejectPort(new Error("Could not allocate local backend port.")));
        return;
      }
      const { port } = address;
      server.close((closeErr) => {
        if (closeErr) {
          rejectPort(closeErr);
        } else {
          resolvePort(port);
        }
      });
    });
  });
}

function getEmbeddedBackendPath(): string | null {
  const packagedCandidate = join(process.resourcesPath, "backend", "trivim-backend.exe");
  if (app.isPackaged || existsSync(packagedCandidate)) {
    return existsSync(packagedCandidate) ? packagedCandidate : null;
  }
  if (process.env.TRIVIM_USE_BUNDLED_BACKEND === "1") {
    const localCandidate = resolve(currentDirectory, "../../backend-dist/trivim-backend/trivim-backend.exe");
    if (existsSync(localCandidate)) {
      return localCandidate;
    }
  }
  return null;
}

async function waitForBackendReady(baseUrl: string, child: ChildProcess, timeoutMs = 30000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  const readyUrl = `${baseUrl}/health/ready`;
  while (Date.now() < deadline) {
    if (child.exitCode !== null || child.signalCode !== null) {
      throw new Error(`Embedded Trivim backend exited unexpectedly (code ${child.exitCode ?? "unknown"}).`);
    }
    try {
      const response = await fetch(readyUrl);
      if (response.ok) {
        return;
      }
    } catch {
      // Backend still starting up
    }
    await new Promise((resolveDelay) => setTimeout(resolveDelay, 150));
  }
  throw new Error("Timed out waiting for the local Trivim backend to start.");
}

async function startEmbeddedBackend(): Promise<void> {
  const backendExe = getEmbeddedBackendPath();
  if (!backendExe) {
    return;
  }

  const userDataDir = app.getPath("userData");
  const dataDir = join(userDataDir, "data");
  mkdirSync(dataDir, { recursive: true });
  const dbPath = join(dataDir, "memo.db").replace(/\\/g, "/");
  const secrets = await ensureDeviceSecrets();
  const port = await findFreePort();
  const logStream = createWriteStream(join(userDataDir, "backend.log"), { flags: "w" });

  const child = spawn(backendExe, ["--host", "127.0.0.1", "--port", String(port)], {
    cwd: dataDir,
    windowsHide: true,
    stdio: ["ignore", "pipe", "pipe"],
    env: {
      ...process.env,
      APP_ENV: "production",
      APP_DATA_DIR: dataDir,
      DATABASE_URL: `sqlite:///${dbPath}`,
      JWT_SECRET: secrets.jwtSecret,
      STORAGE_ENCRYPTION_KEY: secrets.storageEncryptionKey,
      STORAGE_ENCRYPTION_ENABLED: "true",
      EMBEDDING_PROVIDER: "local",
      CELERY_TASK_ALWAYS_EAGER: "true",
      RATE_LIMIT_BACKEND: "memory",
      ACCESS_TOKEN_MINUTES: "5256000",
    },
  });

  child.stdout?.pipe(logStream);
  child.stderr?.pipe(logStream);
  backendProcess = child;

  const apiBase = `http://127.0.0.1:${port}/api/v1`;
  await waitForBackendReady(apiBase, child);
  embeddedApiBaseUrl = apiBase;
}

function stopEmbeddedBackend(): void {
  const child = backendProcess;
  backendProcess = null;
  if (!child || child.exitCode !== null || child.killed) {
    return;
  }
  try {
    child.kill();
  } catch {
    // Ignore errors when process already exited
  }
}

function isTrustedOrigin(value: string): boolean {
  try {
    const parsed = new URL(value);
    const origin = `${parsed.protocol}//${parsed.host}`;
    return trustedOrigins.has(origin);
  } catch {
    return false;
  }
}

function assertTrustedSender(event: Electron.IpcMainInvokeEvent): void {
  const senderUrl = event.senderFrame?.url;
  if (!event.senderFrame || event.senderFrame !== event.sender.mainFrame || !senderUrl || !isTrustedOrigin(senderUrl)) {
    throw new Error("Untrusted Trivim desktop renderer.");
  }
}

function contentTypeFor(path: string): string {
  const types: Record<string, string> = {
    ".css": "text/css",
    ".html": "text/html",
    ".js": "text/javascript",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
  };
  return types[extname(path).toLowerCase()] ?? "application/octet-stream";
}

async function serveRenderer(request: Request): Promise<Response> {
  const url = new URL(request.url);
  if (url.hostname !== "app") {
    return new Response("Not found", { status: 404 });
  }
  const relativePath = decodeURIComponent(url.pathname).replace(/^\/+/, "");
  const targetPath = resolve(rendererDirectory, relativePath || "index.html");
  if (targetPath !== join(rendererDirectory, "index.html") && !targetPath.startsWith(`${rendererDirectory}${sep}`)) {
    return new Response("Forbidden", { status: 403 });
  }
  try {
    const body = await readFile(targetPath);
    return new Response(body, {
      headers: { "content-type": contentTypeFor(targetPath) },
    });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      return new Response("Not found", { status: 404 });
    }
    throw error;
  }
}

function installMicrophonePermissions(): void {
  const defaultSession = session.defaultSession;
  defaultSession.setPermissionCheckHandler((webContents, permission, origin, details) => {
    const target = origin && origin !== "null" ? origin : webContents?.getURL() || "";
    if (!isTrustedOrigin(target)) {
      return false;
    }
    if (permission === "media") {
      const mediaType = details && "mediaType" in details ? details.mediaType : undefined;
      return mediaType === undefined || mediaType === "audio" || mediaType === "unknown";
    }
    return false;
  });
  defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    const targetUrl =
      details.requestingUrl && details.requestingUrl !== "null"
        ? details.requestingUrl
        : webContents?.getURL() || "";
    if (!isTrustedOrigin(targetUrl)) {
      callback(false);
      return;
    }
    if (permission === "display-capture") {
      callback(true);
      return;
    }
    if (permission === "media") {
      const mediaTypes = "mediaTypes" in details ? details.mediaTypes : undefined;
      const allowed = !Array.isArray(mediaTypes) || mediaTypes.length === 0 || mediaTypes.includes("audio");
      callback(allowed);
      return;
    }
    callback(false);
  });
  defaultSession.setDisplayMediaRequestHandler(async (_request, callback) => {
    try {
      let sources = await desktopCapturer.getSources({ types: ["screen"] });
      if (sources.length === 0) {
        sources = await desktopCapturer.getSources({ types: ["window"] });
      }
      if (sources.length > 0) {
        callback({ video: sources[0], audio: "loopback" });
        return;
      }
    } catch {
      // Fall back to empty grant if screen sources cannot be enumerated.
    }
    callback({});
  });
}

function installSessionHandlers(): void {
  ipcMain.handle("session:get", async (event) => {
    assertTrustedSender(event);
    if (!existsSync(sessionPath)) {
      return null;
    }
    if (!safeStorage.isEncryptionAvailable()) {
      throw new Error("Secure desktop storage is unavailable on this device.");
    }
    return safeStorage.decryptString(await readFile(sessionPath));
  });

  ipcMain.handle("session:set", async (event, token: unknown) => {
    assertTrustedSender(event);
    if (typeof token !== "string" || token.length === 0 || token.length > 8192) {
      throw new Error("Invalid session token.");
    }
    if (!safeStorage.isEncryptionAvailable()) {
      throw new Error("Secure desktop storage is unavailable on this device.");
    }
    const temporaryPath = `${sessionPath}.tmp`;
    await writeFile(temporaryPath, safeStorage.encryptString(token));
    await rename(temporaryPath, sessionPath);
  });

  ipcMain.handle("session:clear", async (event) => {
    assertTrustedSender(event);
    await rm(sessionPath, { force: true });
  });

  ipcMain.on("app:get-api-base", (event) => {
    const senderUrl = event.senderFrame?.url ?? "";
    const trusted =
      event.senderFrame === event.sender.mainFrame &&
      (senderUrl === "about:blank" || senderUrl === "" || isTrustedOrigin(senderUrl));
    event.returnValue = trusted ? embeddedApiBaseUrl : null;
  });

  ipcMain.handle("app:version", (event) => {
    assertTrustedSender(event);
    return app.getVersion();
  });
}

function createWindow(): void {
  const iconPath = join(currentDirectory, "../../build/icon.png");
  const window = new BrowserWindow({
    title: "Trivim",
    width: 1180,
    height: 820,
    minWidth: 760,
    minHeight: 640,
    backgroundColor: "#183d2a",
    icon: existsSync(iconPath) ? iconPath : undefined,
    autoHideMenuBar: true,
    webPreferences: {
      preload: join(currentDirectory, "../preload/index.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  window.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("https://mail.google.com/")) {
      void shell.openExternal(url);
    }
    return { action: "deny" };
  });
  window.webContents.on("will-navigate", (event, url) => {
    if (!isTrustedOrigin(url)) {
      event.preventDefault();
    }
  });

  const developmentUrl = process.env.VITE_DEV_SERVER_URL;
  if (developmentUrl) {
    void window.loadURL(developmentUrl);
  } else {
    void window.loadURL("memo://app/index.html");
  }
}

installSessionHandlers();

app.whenReady().then(async () => {
  try {
    await startEmbeddedBackend();
  } catch (error) {
    stopEmbeddedBackend();
    const message = error instanceof Error ? error.message : String(error);
    dialog.showErrorBox(
      "Trivim Backend Startup Failed",
      `${message}\n\nCheck logs at: ${join(app.getPath("userData"), "backend.log")}`,
    );
    app.quit();
    return;
  }

  protocol.handle("memo", serveRenderer);
  installMicrophonePermissions();
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("before-quit", () => {
  stopEmbeddedBackend();
});

app.on("will-quit", () => {
  stopEmbeddedBackend();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
