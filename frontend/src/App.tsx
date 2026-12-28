// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Bell,
  BookOpen,
  Bot,
  ChartScatter,
  CircleAlert,
  ExternalLink,
  FlaskConical,
  Gauge,
  LayoutDashboard,
  LogOut,
  LockOpen,
  MessagesSquare,
  Settings as SettingsIcon,
  RefreshCcw,
  ShieldCheck,
  UserCheck,
  X,
  Headphones,
} from "lucide-react";
import { type ComponentType, Fragment, useEffect, useLayoutEffect, useRef, useState } from "react";
import { NavLink, Navigate, Outlet, Route, Routes, useLocation } from "react-router-dom";
import { AdminOnly, AdminPage } from "./components/Access";
import { ThemeToggle } from "./components/Brand";
import { DemoJobScreen, useDemoBanner } from "./components/Demo";
import { RefusedNotice } from "./components/RefusedNotice";
import { ProjectSwitcher } from "./components/ProjectSwitcher";
import { Badge } from "./components/ui/badge";
import { ErrorNote, Loading, cx, useDocumentTitle, useSectionTitle } from "./components/ui";
import { errorText, get } from "./lib/api";
import { authClient, roleLabel, useCanEdit, useSession } from "./lib/auth";
import { useDemoJob } from "./lib/demo";
import { isStale, shownProject, useProjectTab } from "./lib/projectTab";
import { ProjectChangedDialog } from "./components/ProjectChangedDialog";
import { missingKeysText } from "./lib/format";
import { asCallPage, useAgents, useAlerts, useMe, useSettings } from "./lib/hooks";
import { stateOf } from "./components/alerts/model";
import { type Feature, useApiDocs, useFeatureCheck, useFeatures, useInsecureHttp } from "./lib/features";
import { claimPrefs, setAgentScope, useAgentScope, usePrefsOwner } from "./lib/prefs";
import type { LoopSummary } from "./lib/loopTypes";
import type { CallBrief, CallPage } from "./lib/types";
import AgentDetail from "./pages/AgentDetail";
import Agents from "./pages/Agents";
import Alerts from "./pages/Alerts";
import CallDetail from "./pages/CallDetail";
import Insights from "./pages/Insights";
import Invite from "./pages/Invite";
import Login from "./pages/Login";
import ResetPassword from "./pages/ResetPassword";
import MetricEditor from "./pages/MetricEditor";
import MetricLibrary from "./pages/MetricLibrary";
import Metrics from "./pages/Metrics";
import Onboarding from "./pages/Onboarding";
import Settings from "./pages/Settings";
import { CallsRoute, OverviewRoute } from "./pages/TabbedRoutes";
import Loop from "./pages/Loop";
import Sme from "./pages/Sme";
import ContactCenter from "./pages/ContactCenter";
import SystemOfRecord from "./pages/SystemOfRecord";
import TestRun from "./pages/TestRun";
import TestSuite from "./pages/TestSuite";
import TestSuites from "./pages/TestSuites";
import { useAskBeforeDiscarding } from "./components/UnsavedDialog";

interface NavItem {
  to: string;
  label: string;
  icon: ComponentType<{ className?: string }>;
  end?: boolean;
  /** Opens outside the app in a new tab. */
  external?: boolean;
  count?: number | null;
  /** A red count: what needs a person. Not shown at zero. */
  alertCount?: number | null;
  dot?: boolean;
  /** Shown only when this feature is on (backend/app/features.py); none: always. */
  feature?: Feature;
}

// the nav frame is dark in both themes: its rows take their colours from the nav-* tokens, not from the page's
const ITEM_CLASS = "group/nav relative mb-px block rounded-[7px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-nav-ring max-[899px]:mx-auto max-[899px]:w-9";
const ROW_CLASS = "flex h-8 items-center gap-2.5 rounded-[7px] px-2 text-[13px] transition-colors max-[899px]:justify-center max-[899px]:px-0";
const ROW_IDLE = "text-nav-ink-2 group-hover/nav:bg-nav-hover group-hover/nav:text-nav-ink";
const ROW_ACTIVE = "bg-nav-pill font-medium text-nav-pill-ink";

/** `nav-calls`, `nav-overview`, ...: a stable hook for end-to-end tests. */
function navTestId(to: string): string {
  return `nav-${to === "/" ? "overview" : to.replace(/^\//, "").replace(/\//g, "-")}`;
}

function NavRow({ item }: { item: NavItem }) {
  const inner = (active: boolean) => (
    // the open page's row is the solid cobalt pill; `nav-active` is the pill itself
    <span data-testid={active ? "nav-active" : undefined} className={cx(ROW_CLASS, active ? ROW_ACTIVE : ROW_IDLE)}>
      <span className="relative shrink-0">
        <item.icon className={cx("h-4 w-4", !active && "text-nav-faint group-hover/nav:text-nav-ink")} />
        {item.dot && <span className="absolute -right-[3px] -top-[3px] h-[7px] w-[7px] rounded-full bg-red-500 ring-[1.5px] ring-sidebar" />}
      </span>
      <span className="min-w-0 flex-1 truncate max-[899px]:hidden">{item.label}</span>
      {item.count !== undefined && item.count !== null && <span className={cx("text-[11.5px] tabular-nums max-[899px]:hidden", !active && "text-nav-faint")}>{item.count.toLocaleString()}</span>}
      {item.external && <ExternalLink className={cx("h-3 w-3 shrink-0 max-[899px]:hidden", !active && "text-nav-faint")} aria-hidden="true" />}
      {!!item.alertCount && (
        <Badge variant="destructive" data-testid={`${navTestId(item.to)}-count`} title={`${item.alertCount.toLocaleString()} need a person`} className="rounded-full border-transparent bg-nav-bad px-1.5 tabular-nums text-nav-bad-ink max-[899px]:hidden">
          {item.alertCount.toLocaleString()}
        </Badge>
      )}
    </span>
  );
  if (item.external) {
    return (
      <a href={item.to} target="_blank" rel="noreferrer" data-testid={navTestId(item.to)} title={item.label} aria-label={item.label} className={ITEM_CLASS}>
        {inner(false)}
      </a>
    );
  }
  return (
    <NavLink
      to={item.to}
      end={item.end}
      data-testid={navTestId(item.to)}
      title={item.dot ? `${item.label}: something is alerting` : item.label}
      aria-label={item.alertCount ? `${item.label}, ${item.alertCount.toLocaleString()} ${item.alertCount === 1 ? "needs" : "need"} a person` : item.label}
      className={ITEM_CLASS}
    >
      {({ isActive }) => inner(isActive)}
    </NavLink>
  );
}

/** The agent picked on the Agents page, shown under that nav row so the scope is never hidden. */
function ScopedAgentRow() {
  const agents = useAgents();
  const scope = useAgentScope();
  // A remembered agent that no longer exists falls back to all agents.
  useEffect(() => {
    if (scope !== null && agents.data && !agents.data.some((a) => a.id === scope)) setAgentScope(null);
  }, [scope, agents.data]);
  const agent = scope === null ? null : (agents.data ?? []).find((a) => a.id === scope);
  if (!agent) return null;
  return (
    <div data-testid="nav-agent-scope" data-agent-id={agent.id} className="mb-1 ml-[15px] flex items-center gap-1 border-l border-nav-line pl-[13px] max-[899px]:hidden">
      <NavLink to={`/agents/${agent.id}`} title={`Lists across the app show only ${agent.name}`} className="min-w-0 flex-1 truncate py-1 text-[12px] text-nav-ink-2 hover:text-nav-ink hover:underline">
        {agent.name}
      </NavLink>
      <button type="button" data-testid="nav-agent-scope-clear" title="Show every agent again" aria-label="Show every agent again" onClick={() => setAgentScope(null)} className="flex h-[24px] w-[24px] shrink-0 items-center justify-center rounded text-nav-faint hover:bg-nav-hover hover:text-nav-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-nav-ring">
        <X className="h-3 w-3" />
      </button>
    </div>
  );
}

function useNav(): { heading?: string; items: NavItem[] }[] {
  const on = useFeatureCheck();
  const apiDocs = useApiDocs();
  // The whole project, never narrowed by the agent picked on the Agents page: an agent with no conversations, or an id left from
  // another project, made this read 0 in a project that has conversations.
  const calls = useQuery({
    queryKey: ["calls", "count"],
    queryFn: async () => asCallPage(await get<CallPage | CallBrief[]>("/calls", { paged: true, limit: 1, environment: "production" })).total,
    staleTime: 30_000,
    enabled: on("conversations"),
  });
  // the same query as the Overview's loop band and the Production loop page share
  const loop = useQuery({ queryKey: ["loop", "summary", {}], queryFn: () => get<LoopSummary>("/loop/summary", {}), enabled: on("loop") });
  const alerts = useAlerts();
  const breached = (alerts.data ?? []).some((a) => stateOf(a) === "breached");
  const groups: { heading?: string; items: NavItem[] }[] = [
    // Trends is a tab of this page: it stays while either is on
    { items: [{ to: "/", label: "Overview", icon: LayoutDashboard, end: true, feature: on("overview") || !on("online_evals") ? "overview" : undefined }] },
    {
      heading: "Production",
      items: [
        // a count is shown only once it is known: while it loads or if it failed, none (never 0)
        { to: "/calls", label: "Conversations", icon: MessagesSquare, count: calls.isSuccess ? calls.data : null, feature: "conversations" },
        { to: "/alerts", label: "Alerts", icon: Bell, dot: breached, feature: "alerts" },
        { to: "/insights", label: "Insights", icon: ChartScatter, feature: "insights" },
        { to: "/loop", label: "Production loop", icon: RefreshCcw, alertCount: loop.isSuccess ? loop.data.issues?.escalated : null, feature: "loop" },
        { to: "/sme", label: "Expert review", icon: UserCheck, feature: "review" },
        { to: "/contact-center", label: "Contact center", icon: Headphones },
      ],
    },
    { heading: "Pre-production", items: [{ to: "/test-suites", label: "Test suites", icon: FlaskConical, feature: "test_suites" }] },
    { heading: "Governance", items: [{ to: "/system-of-record", label: "System of Record", icon: ShieldCheck }] },
    {
      heading: "Set up",
      items: [
        { to: "/agents", label: "Agents", icon: Bot, feature: "agents" },
        { to: "/metrics", label: "Metrics", icon: Gauge, feature: "metrics" },
        { to: "/settings", label: "Settings", icon: SettingsIcon },
        ...(apiDocs ? [{ to: "/docs", label: "API reference", icon: BookOpen, external: true }] : []),
      ],
    },
  ];
  return groups.map((g) => ({ ...g, items: g.items.filter((i) => !i.feature || on(i.feature)) })).filter((g) => g.items.length > 0);
}

/** Every project needs the keys listed in `missing_credentials`; until they are added, every page says so. */
function MissingKeysBanner() {
  const settings = useSettings();
  const missing = settings.data?.missing_credentials ?? [];
  // no judge can run (the stack says so): the model key is the first thing missing
  const noJudge = settings.data?.stack?.judge_llm?.ok === false;
  if (missing.length === 0 && !noJudge) return null;
  const { keys, effect } = missingKeysText(missing, noJudge ? (settings.data?.options?.llm_providers ?? []) : undefined);
  return (
    <div data-testid="missing-keys-banner" className="flex items-center gap-2 border-b border-amber-200 bg-amber-50 px-6 py-2 text-[12.5px] text-amber-900">
      <CircleAlert className="h-3.5 w-3.5 shrink-0" />
      <span className="min-w-0 flex-1">This project needs {keys}. {effect}</span>
      <AdminOnly fallback={<span className="shrink-0">Ask an admin to add {missing.length + (noJudge ? 1 : 0) === 1 ? "it" : "them"}.</span>}>
        <NavLink to="/settings/credentials" className="shrink-0 font-medium underline">
          Add key
        </NavLink>
      </AdminOnly>
    </div>
  );
}

/** For admins, who can do something about it: people reach this server without HTTPS (ALLOW_INSECURE_HTTP). */
function InsecureHttpBanner() {
  const insecure = useInsecureHttp();
  if (!useCanEdit() || !insecure) return null;
  return (
    <div data-testid="insecure-http-banner" className="flex items-start gap-2 border-b border-amber-200 bg-amber-50 px-6 py-2 text-[12.5px] text-amber-900 max-sm:px-4">
      <LockOpen className="mt-[3px] h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span className="min-w-0 flex-1">This server runs over plain HTTP: passwords, API keys and conversations cross the network unencrypted. Use it on a network you trust, or put it behind HTTPS.</span>
    </div>
  );
}

function Shell() {
  useSectionTitle();
  const me = useMe();
  const qc = useQueryClient();
  const nav = useNav();
  const [newProject, setNewProject] = useState(0);
  const demoBanner = useDemoBanner(() => setNewProject((n) => n + 1));
  const { guarded, dialog: unsavedDialog } = useAskBeforeDiscarding();
  const [signOutError, setSignOutError] = useState("");
  const signOut = () =>
    guarded(async () => {
      setSignOutError("");
      try {
        // signOut answers with its error instead of throwing it
        const { error } = await authClient.signOut();
        if (error) throw new Error(error.message || "Signing out failed. Try again.");
        qc.clear();
      } catch (err) {
        setSignOutError(errorText(err));
        throw err;
      }
    });
  const user = me.data?.user;
  return (
    <div className="flex min-h-screen">
      <aside data-testid="app-nav" className="fixed inset-y-0 left-0 z-30 flex w-[56px] flex-col border-r border-nav-line bg-sidebar text-nav-ink min-[900px]:w-[228px]">
        <div className="h-3 shrink-0" />
        <ProjectSwitcher current={me.data?.project} openNew={newProject} />
        <nav className="scroll-thin flex-1 overflow-y-auto border-t border-nav-line px-2 py-3">
          {nav.map((group, gi) => (
            <div key={gi} className={gi > 0 ? "mt-4 max-[899px]:mt-2.5" : ""}>
              {group.heading && <div className="mb-1 px-2 text-[11px] font-medium text-nav-faint max-[899px]:hidden">{group.heading}</div>}
              {group.heading && <div className="mx-auto mb-2.5 h-px w-5 bg-nav-line min-[900px]:hidden" />}
              {group.items.map((item) => (
                <Fragment key={item.to}>
                  <NavRow item={item} />
                  {item.to === "/agents" && <ScopedAgentRow />}
                </Fragment>
              ))}
            </div>
          ))}
        </nav>
        <div className="border-t border-nav-line p-2.5 max-[899px]:px-0">
          <div className="flex items-center gap-2 max-[899px]:flex-col">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-nav-hover text-[12px] font-semibold uppercase text-nav-ink" title={user?.email ?? undefined}>
              {(user?.name || user?.email || "?").charAt(0)}
            </div>
            <div className="min-w-0 flex-1 max-[899px]:hidden">
              <div className="truncate text-[12.5px] font-medium text-nav-ink">{user?.name || user?.email || "Signed in"}</div>
              <div className="truncate text-[11.5px] text-nav-faint">{roleLabel(me.data?.role ?? "")}</div>
            </div>
            <ThemeToggle className="text-nav-faint hover:bg-nav-hover hover:text-nav-ink focus-visible:ring-nav-ring" />
            <button
              type="button"
              data-testid="nav-sign-out"
              title="Sign out"
              aria-label="Sign out"
              onClick={signOut}
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-nav-faint hover:bg-nav-hover hover:text-nav-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-nav-ring"
            >
              <LogOut className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </aside>
      {unsavedDialog}
      <main className="ml-[56px] min-w-0 flex-1 min-[900px]:ml-[228px]">
        <InsecureHttpBanner />
        {signOutError && (
          <div data-testid="sign-out-error" className="px-6 pt-3">
            <ErrorNote error={`You are still signed in. ${signOutError}`} />
          </div>
        )}
        {/* one of these two at a time: the demo's own says that a key is needed */}
        {demoBanner ?? (!me.isPending && <MissingKeysBanner />)}
        <Outlet />
      </main>
    </div>
  );
}

/** An old address: its page now lives at `to`. The query parameters go along, and the entry is replaced, so Back does not return here. */
function MovedTo({ to, tab }: { to: string; tab?: string }) {
  const { search } = useLocation();
  const params = new URLSearchParams(search);
  if (tab) params.set("tab", tab);
  return <Navigate replace to={{ pathname: to, search: params.toString() }} />;
}

function NotFound() {
  useDocumentTitle("Page not found");
  return (
    <div data-testid="not-found" className="px-6 py-20 text-center">
      <div className="kicker mb-2">404</div>
      <div className="text-[20px] font-semibold tracking-[-0.03em]">
        Nothing lives <span className="font-normal text-zinc-400">here.</span>
      </div>
      <p className="mt-1.5 text-zinc-500">This address does not match any page in Eval Factory.</p>
      <NavLink to="/" className="mt-3 inline-block text-link hover:underline">
        Go to the overview
      </NavLink>
    </div>
  );
}

export default function App() {
  return (
    <>
      <Screens />
      <RefusedNotice />
    </>
  );
}

function Screens() {
  const session = useSession();
  const location = useLocation();
  const qc = useQueryClient();
  const userId = session.data?.user.id;
  const orgId = session.data?.organization?.id;
  const role = session.data?.role;
  const features = useFeatures();
  const on = useFeatureCheck();

  // Another person, another project or another role: nothing cached for the previous one may show. Only on a real change: the
  // first session load (nothing -> someone) must not wipe the cache, or the queries the pages have just started lose
  // their data and stay on "Loading…" until the next navigation. resetQueries (not clear) keeps the pages subscribed
  // and refetches what is on screen.
  // while another tab's switch is waiting for the user's answer, this tab keeps the project it shows.
  useProjectTab(orgId, session.data?.organization?.name);
  const stale = isStale(orgId);
  const sessionKey = useRef<string | null>(null);
  useEffect(() => {
    if (session.isPending || stale) return;
    const key = `${userId ?? ""}:${orgId ?? ""}:${role ?? ""}`;
    const prev = sessionKey.current;
    sessionKey.current = key;
    if (prev !== null && prev !== key) void qc.resetQueries();
  }, [session.isPending, stale, userId, orgId, role, qc]);

  // The agent filter and the like are one person's: gone once they are signed out, or someone else is signed in. A
  // session that could not be read says nothing about either.
  const prefsOwner = usePrefsOwner();
  const known = !session.isPending && (!!userId || !session.error);
  useLayoutEffect(() => {
    if (known) claimPrefs(userId ?? null);
  }, [known, userId]);

  // Only the first read of the session takes the screen: signed out, a window regaining focus reads it again, and a
  // loading screen then would wipe what is typed into the sign-in form.
  const [sessionRead, setSessionRead] = useState(false);
  if (!session.isPending && !sessionRead) setSessionRead(true);

  const demoJob = useDemoJob();
  if (demoJob) return <DemoJobScreen job={demoJob} />;

  // no page may ask with the previous person's filter
  if ((session.isPending && !sessionRead) || (userId && prefsOwner !== userId)) return <Loading label="Signing in" />;
  if (features.isPending) return <Loading label="Loading" />;

  if (!session.data) {
    return (
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route path="/invite/:id" element={<Login invite />} />
        <Route path="/reset-password" element={<ResetPassword />} />
        <Route path="*" element={<Navigate to="/login" replace state={{ from: location.pathname + location.search }} />} />
      </Routes>
    );
  }

  if (!session.data.organization) {
    return (
      <Routes>
        <Route path="/invite/:id" element={<Invite />} />
        <Route path="/reset-password" element={<ResetPassword />} />
        <Route path="*" element={<Onboarding />} />
      </Routes>
    );
  }

  const pinned = stale ? shownProject() : null;
  return (
    <>
      <Routes>
        <Route path="/login" element={<Navigate to="/" replace />} />
        <Route path="/invite/:id" element={<Invite />} />
        <Route path="/reset-password" element={<ResetPassword />} />
        <Route element={<Shell />}>
          <Route index element={on("overview") || on("online_evals") ? <OverviewRoute /> : <Navigate to={on("conversations") ? "/calls" : "/settings"} replace />} />
          {on("agents") && <Route path="agents" element={<Agents />} />}
          {on("agents") && <Route path="agents/:id" element={<AgentDetail />} />}
          {on("metrics") && <Route path="metrics" element={<Metrics />} />}
          {on("metrics") && <Route path="metrics/library" element={<MetricLibrary />} />}
          {on("metrics") && <Route path="metrics/new" element={<AdminPage title="New metric" kicker="Metrics" back={{ to: "/metrics", label: "Metrics" }}><MetricEditor /></AdminPage>} />}
          {on("metrics") && <Route path="metrics/:id" element={<MetricEditor />} />}
          {(on("conversations") || on("traces")) && <Route path="calls" element={<CallsRoute />} />}
          {on("conversations") && <Route path="calls/:id" element={<CallDetail />} />}
          {on("online_evals") && <Route path="monitor" element={<MovedTo to="/" tab="trends" />} />}
          {on("review") && <Route path="sme" element={<Sme />} />}
          <Route path="contact-center" element={<ContactCenter />} />
          {on("loop") && <Route path="loop" element={<Loop />} />}
          {on("insights") && <Route path="insights" element={<Insights />} />}
          {on("alerts") && <Route path="alerts" element={<Alerts />} />}
          {on("test_suites") && ["test-suites", "test-suites/runs", "test-suites/personas", "test-suites/profiles"].map((path) => <Route key={path} path={path} element={<TestSuites />} />)}
          {on("test_suites") && <Route path="test-suites/:id" element={<TestSuite />} />}
          {on("test_suites") && <Route path="test-suites/runs/:id" element={<TestRun />} />}
          {on("logs") && <Route path="observability" element={<MovedTo to="/settings/activity" />} />}
          {on("traces") && <Route path="traces" element={<MovedTo to="/calls" tab="traces" />} />}
          <Route path="system-of-record" element={<SystemOfRecord />} />
          <Route path="settings" element={<Settings />} />
          <Route path="settings/:tab" element={<Settings />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
      {pinned && session.data.organization && <ProjectChangedDialog from={pinned} to={{ id: session.data.organization.id, name: session.data.organization.name }} />}
    </>
  );
}
