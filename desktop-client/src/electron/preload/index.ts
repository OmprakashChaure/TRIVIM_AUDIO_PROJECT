import { contextBridge, ipcRenderer } from "electron";

const apiBase: string | null = ipcRenderer.sendSync("app:get-api-base") || null;

contextBridge.exposeInMainWorld("memoDesktop", {
  getSession: (): Promise<string | null> => ipcRenderer.invoke("session:get"),
  saveSession: (token: string): Promise<void> => ipcRenderer.invoke("session:set", token),
  clearSession: (): Promise<void> => ipcRenderer.invoke("session:clear"),
  getVersion: (): Promise<string> => ipcRenderer.invoke("app:version"),
  apiBase,
});
