import { lazy, Suspense } from "react";
import { LoaderCircle } from "lucide-react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import AppShell from "./components/AppShell";
import { DemoModeProvider } from "./lib/DemoMode";

const Analytics = lazy(() => import("./pages/Analytics"));
const DatasetExplorer = lazy(() => import("./pages/DatasetExplorer"));
const Detection = lazy(() => import("./pages/Detection"));
const Experiments = lazy(() => import("./pages/Experiments"));
const Generator = lazy(() => import("./pages/Generator"));
const Overview = lazy(() => import("./pages/Overview"));
const Training = lazy(() => import("./pages/Training"));

function RouteLoading() {
  return (
    <div className="flex min-h-[50vh] items-center justify-center gap-2 text-[12px] text-slate-400">
      <LoaderCircle size={16} className="animate-spin text-forest-600" />
      Opening research view…
    </div>
  );
}

export default function App() {
  return (
    <DemoModeProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<AppShell />}>
            <Route index element={<Navigate to="/overview" replace />} />
            <Route path="/overview" element={<Suspense fallback={<RouteLoading />}><Overview /></Suspense>} />
            <Route path="/dataset" element={<Suspense fallback={<RouteLoading />}><DatasetExplorer /></Suspense>} />
            <Route path="/generator" element={<Suspense fallback={<RouteLoading />}><Generator /></Suspense>} />
            <Route path="/detection" element={<Suspense fallback={<RouteLoading />}><Detection /></Suspense>} />
            <Route path="/training" element={<Suspense fallback={<RouteLoading />}><Training /></Suspense>} />
            <Route path="/experiments" element={<Suspense fallback={<RouteLoading />}><Experiments /></Suspense>} />
            <Route path="/analytics" element={<Suspense fallback={<RouteLoading />}><Analytics /></Suspense>} />
            <Route path="*" element={<Navigate to="/overview" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </DemoModeProvider>
  );
}
