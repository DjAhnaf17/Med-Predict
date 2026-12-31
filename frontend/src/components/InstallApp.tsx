"use client";

import {
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Download, Share, X } from "lucide-react";

interface InstallEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

const InstallContext = createContext<{
  installed: boolean;
  prompt: InstallEvent | null;
  clear: () => void;
} | null>(null);

export function InstallProvider({ children }: { children: ReactNode }) {
  const [prompt, setPrompt] = useState<InstallEvent | null>(null);
  const [installed, setInstalled] = useState(false);

  useEffect(() => {
    if (process.env.NODE_ENV === "production" && "serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {
        console.warn("Med-Predict offline screen unavailable.");
      });
    }
    const offer = (event: Event) => {
      event.preventDefault();
      setPrompt(event as InstallEvent);
    };
    const complete = () => {
      setPrompt(null);
      setInstalled(true);
    };
    window.addEventListener("beforeinstallprompt", offer);
    window.addEventListener("appinstalled", complete);
    return () => {
      window.removeEventListener("beforeinstallprompt", offer);
      window.removeEventListener("appinstalled", complete);
    };
  }, []);

  return (
    <InstallContext.Provider
      value={{ prompt, installed, clear: () => setPrompt(null) }}
    >
      {children}
    </InstallContext.Provider>
  );
}

export function InstallButton() {
  const install = useContext(InstallContext);
  const help = useRef<HTMLDialogElement>(null);
  if (!install || install.installed) return null;

  async function requestInstall() {
    const event = install?.prompt;
    if (event) {
      install.clear();
      try {
        await event.prompt();
        await event.userChoice;
        return;
      } catch {
        // A browser can invalidate a previously offered prompt.
      }
    }
    help.current?.showModal();
  }

  return (
    <>
      <button
        type="button"
        className="install-app"
        aria-label="Install app, Med-Predict"
        title="Install Med-Predict"
        onClick={requestInstall}
      >
        <Download size={18} aria-hidden />
        <span>Install app</span>
      </button>
      <dialog
        className="install-help"
        aria-label="Install Med-Predict"
        ref={help}
        onClick={(e) => {
          if (e.target === e.currentTarget) help.current?.close();
        }}
      >
        <div>
          <button
            className="icon-action"
            aria-label="Close install instructions"
            onClick={() => help.current?.close()}
          >
            <X size={20} />
          </button>
          <h2>Install Med-Predict</h2>
          <p>
            <strong>iPhone or iPad</strong>
            <br />
            In Safari, tap <Share size={16} aria-hidden /> Share, then Add to
            Home Screen and Add.
          </p>
          <p>
            <strong>Android or desktop</strong>
            <br />
            Open your browser menu and choose Install app or Add to Home screen
            if available.
          </p>
          <p>
            Use a secure connection in a supported browser. You’ll need internet
            access to open your records.
          </p>
        </div>
      </dialog>
    </>
  );
}
