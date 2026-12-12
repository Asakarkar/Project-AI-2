import { createContext, useContext, useMemo, useState } from "react";
import type { PropsWithChildren } from "react";

type DemoModeValue = {
  demoMode: boolean;
  setDemoMode: (enabled: boolean) => void;
};

const DemoModeContext = createContext<DemoModeValue | null>(null);
const STORAGE_KEY = "project-ai-2-demo-mode";

function getInitialDemoMode(): boolean {
  const saved = window.localStorage.getItem(STORAGE_KEY);
  if (saved !== null) return saved === "true";
  return import.meta.env.VITE_DEMO_MODE === "true";
}

export function DemoModeProvider({ children }: PropsWithChildren) {
  const [demoMode, updateDemoMode] = useState(getInitialDemoMode);
  const value = useMemo(
    () => ({
      demoMode,
      setDemoMode: (enabled: boolean) => {
        window.localStorage.setItem(STORAGE_KEY, String(enabled));
        updateDemoMode(enabled);
      },
    }),
    [demoMode],
  );
  return <DemoModeContext.Provider value={value}>{children}</DemoModeContext.Provider>;
}

export function useDemoMode(): DemoModeValue {
  const value = useContext(DemoModeContext);
  if (!value) throw new Error("useDemoMode must be used within DemoModeProvider.");
  return value;
}
