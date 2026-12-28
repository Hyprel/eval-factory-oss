// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, RouterProvider, useRouteError } from "react-router-dom";
import { Button } from "./components/ui/button";
import App from "./App";
import { TooltipProvider } from "./components/ui/tooltip";
import { ApiError, isAway } from "./lib/api";
import { AWAY_MS } from "./lib/hooks";
import "./index.css";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5_000,
      refetchOnWindowFocus: false,
      // a page whose data cannot be read right now comes back by itself; a query with an interval of its own does the same
      refetchInterval: (q) => (isAway(q.state.error) ? AWAY_MS : false),
      retry: (count, err) => !(err instanceof ApiError && err.status >= 400 && err.status < 500) && count < 1,
    },
    mutations: { retry: false },
  },
});

/** A page that crashes while rendering: a sentence and a way out, never the stack. */
function CrashNotice() {
  console.error(useRouteError());
  return (
    <div role="alert" className="mx-auto mt-24 max-w-md space-y-3 px-4 text-center" data-testid="crash-notice">
      <h1 className="text-[17px] font-semibold">Something went wrong on this page</h1>
      <p className="text-[13px] text-muted-foreground">It could not be shown. Reloading usually fixes it.</p>
      <Button onClick={() => window.location.reload()}>Reload</Button>
    </div>
  );
}

// A data router, so a page with unsaved work can ask before the app leaves it (useBlocker). One splat route: App still owns its <Routes>.
const router = createBrowserRouter([
  {
    path: "*",
    errorElement: <CrashNotice />,
    element: (
      <TooltipProvider delayDuration={200}>
        <App />
      </TooltipProvider>
    ),
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);
