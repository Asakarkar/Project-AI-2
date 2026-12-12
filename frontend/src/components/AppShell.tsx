import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  ChevronDown,
  Database,
  FlaskConical,
  ImagePlus,
  Leaf,
  Menu,
  MoonStar,
  ScanSearch,
  X,
} from "lucide-react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { api } from "../lib/api";
import { useDemoMode } from "../lib/DemoMode";

const navigation = [
  { label: "Research overview", path: "/overview", icon: BookOpen },
  { label: "Dataset explorer", path: "/dataset", icon: Database },
  { label: "Synthetic generator", path: "/generator", icon: ImagePlus },
  { label: "Wildlife detection", path: "/detection", icon: ScanSearch },
  { label: "Model training", path: "/training", icon: Activity },
  { label: "Research experiments", path: "/experiments", icon: FlaskConical },
  { label: "Analytics", path: "/analytics", icon: BarChart3 },
];

export default function AppShell() {
  const { demoMode, setDemoMode } = useDemoMode();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const location = useLocation();

  useEffect(() => {
    let active = true;
    if (demoMode) {
      setApiOnline(null);
      return () => {
        active = false;
      };
    }
    const check = () =>
      api
        .get("/health", { timeout: 3500 })
        .then(() => active && setApiOnline(true))
        .catch(() => active && setApiOnline(false));
    void check();
    const timer = window.setInterval(check, 20_000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [demoMode]);

  useEffect(() => setSidebarOpen(false), [location.pathname]);

  return (
    <div className="min-h-screen bg-paper text-ink">
      {sidebarOpen && (
        <button
          aria-label="Close navigation"
          className="fixed inset-0 z-30 bg-ink/35 backdrop-blur-sm lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}
      <aside
        className={`sidebar-shell fixed inset-y-0 left-0 z-40 flex w-[264px] flex-col border-r border-[#e8ede5] bg-white px-5 pb-5 pt-6 transition-transform duration-300 lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center justify-between px-1">
          <NavLink to="/overview" className="flex items-center gap-3">
            <div className="brand-mark">
              <Leaf size={19} strokeWidth={2.2} />
            </div>
            <div>
              <div className="text-[17px] font-semibold tracking-[-0.04em] text-ink">
                Fieldnotes
              </div>
              <div className="text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-400">
                Wildlife AI lab
              </div>
            </div>
          </NavLink>
          <button
            className="icon-button lg:hidden"
            aria-label="Close navigation"
            onClick={() => setSidebarOpen(false)}
          >
            <X size={18} />
          </button>
        </div>

        <div className="mt-10 px-2 text-[10px] font-semibold uppercase tracking-[0.17em] text-slate-400">
          Research workspace
        </div>
        <nav className="mt-3 space-y-1">
          {navigation.map(({ label, path, icon: Icon }) => (
            <NavLink
              key={path}
              to={path}
              className={({ isActive }) =>
                `nav-link ${isActive ? "nav-link-active" : ""}`
              }
            >
              <Icon size={17} strokeWidth={1.8} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="mt-auto">
          <div className="night-card overflow-hidden rounded-2xl p-4">
            <div className="relative z-10 flex items-center justify-between">
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-xl bg-white/10 text-[#d3e2be]">
                <MoonStar size={16} />
              </span>
              <span className="rounded-full border border-white/15 px-2 py-1 text-[9px] font-semibold uppercase tracking-[0.14em] text-[#c5d5bb]">
                Field study
              </span>
            </div>
            <p className="relative z-10 mt-4 text-[13px] font-medium leading-5 text-white">
              Night-time detection, made measurable.
            </p>
            <p className="relative z-10 mt-1 text-[11px] leading-4 text-[#c4d2c0]">
              Compare generated imagery against real held-out observations.
            </p>
            <div className="night-orbit night-orbit-one" />
            <div className="night-orbit night-orbit-two" />
          </div>
          <div className="mt-4 flex items-center gap-2 px-2 text-[10px] text-slate-400">
            <span className="h-1.5 w-1.5 rounded-full bg-forest-500" />
            Project AI 2 <span className="text-slate-300">/</span> v0.1
          </div>
        </div>
      </aside>

      <div className="lg:pl-[264px]">
        <header className="sticky top-0 z-20 flex h-[68px] items-center justify-between border-b border-[#e8ede5] bg-paper/90 px-4 backdrop-blur-xl sm:px-7 lg:px-10">
          <div className="flex items-center gap-3">
            <button
              className="icon-button lg:hidden"
              aria-label="Open navigation"
              onClick={() => setSidebarOpen(true)}
            >
              <Menu size={19} />
            </button>
            <div className="hidden items-center gap-2 text-[12px] text-slate-400 sm:flex">
              <span>Research</span>
              <span className="text-slate-300">/</span>
              <span className="font-medium text-slate-600">
                {navigation.find((item) => item.path === location.pathname)?.label ??
                  "Workspace"}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            {demoMode ? (
              <span className="connection-pill connection-demo">
                <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
                Demo mode
              </span>
            ) : (
              <span
                className={`connection-pill ${
                  apiOnline === true
                    ? "connection-online"
                    : apiOnline === false
                      ? "connection-offline"
                      : ""
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    apiOnline === true
                      ? "bg-forest-500"
                      : apiOnline === false
                        ? "bg-rose-500"
                        : "bg-slate-300"
                  }`}
                />
                {apiOnline === true
                  ? "API connected"
                  : apiOnline === false
                    ? "API unavailable"
                    : "Connecting"}
              </span>
            )}
            <button
              className={`demo-toggle ${demoMode ? "demo-toggle-active" : ""}`}
              onClick={() => setDemoMode(!demoMode)}
              aria-pressed={demoMode}
            >
              <span>{demoMode ? "Demo on" : "Demo data"}</span>
              <ChevronDown size={13} className="hidden sm:block" />
            </button>
          </div>
        </header>

        <main className="mx-auto max-w-[1500px] px-4 pb-12 pt-7 sm:px-7 sm:pt-9 lg:px-10">
          {demoMode && (
            <div className="demo-banner mb-6" role="status">
              <span className="demo-banner-dot" />
              <span>
                Demonstration data is illustrative only — it is not measured project
                output.
              </span>
              <button onClick={() => setDemoMode(false)}>Use live API</button>
            </div>
          )}
          <Outlet />
        </main>
      </div>
    </div>
  );
}
