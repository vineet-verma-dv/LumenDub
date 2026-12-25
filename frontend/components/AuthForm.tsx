"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowRight } from "lucide-react";
import { signIn, signUp } from "@/lib/api";
import { useAuth } from "@/components/AuthProvider";
import { LogoMark } from "@/components/LogoMark";

function safeNext(raw: string | null): string {
  // Only same-site paths; blocks open redirects like //evil.com.
  if (raw && raw.startsWith("/") && !raw.startsWith("//")) return raw;
  return "/jobs";
}

export function AuthForm({ mode }: { mode: "signin" | "signup" }) {
  const router = useRouter();
  const params = useSearchParams();
  const next = safeNext(params.get("next"));
  const { user, loading, setUser } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const isSignUp = mode === "signup";

  useEffect(() => {
    if (!loading && user) router.replace(next);
  }, [loading, user, next, router]);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (busy) return;
    setError(null);
    if (isSignUp && password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    setBusy(true);
    try {
      const u = isSignUp ? await signUp(name, email, password) : await signIn(email, password);
      setUser(u);
      router.replace(next);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg === "Failed to fetch" ? "Cannot reach the server. Try again." : msg);
      setBusy(false);
    }
  }

  const switchHref = `${isSignUp ? "/signin" : "/signup"}?next=${encodeURIComponent(next)}`;

  return (
    <div className="animate-fade-up mx-auto max-w-md pt-6">
      <div className="panel p-8">
        <div className="mb-6 flex h-12 w-12 items-center justify-center rounded-full border border-pearl/20 bg-void/60 text-pearl shadow-glow">
          <LogoMark size={26} className="text-pearl" />
        </div>
        <h1 className="font-display text-3xl fg">
          {isSignUp ? "Create your account" : "Welcome back"}
        </h1>
        <p className="mt-2 text-sm fg-muted">
          {isSignUp
            ? "Your dubs are private — only you can see your videos and activity."
            : "Sign in to see your dubs and start new ones."}
        </p>

        <form onSubmit={onSubmit} className="mt-6 space-y-4">
          {isSignUp && (
            <div>
              <label className="label" htmlFor="name">
                Name
              </label>
              <input
                id="name"
                className="input"
                autoComplete="name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
              />
            </div>
          )}
          <div>
            <label className="label" htmlFor="email">
              Email
            </label>
            <input
              id="email"
              type="email"
              className="input"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />
          </div>
          <div>
            <label className="label" htmlFor="password">
              Password
            </label>
            <input
              id="password"
              type="password"
              className="input"
              autoComplete={isSignUp ? "new-password" : "current-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              minLength={isSignUp ? 8 : undefined}
              required
            />
            {isSignUp && <p className="mt-1.5 text-xs fg-muted">At least 8 characters.</p>}
          </div>

          {error && (
            <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-100">
              {error}
            </div>
          )}

          <button type="submit" className="btn-primary w-full" disabled={busy}>
            {busy ? "Please wait…" : isSignUp ? "Create account" : "Sign in"}
            {!busy && <ArrowRight className="h-4 w-4" />}
          </button>
        </form>

        <p className="mt-6 text-center text-sm fg-muted">
          {isSignUp ? "Already have an account? " : "New to Lumen Dub? "}
          <Link href={switchHref} className="text-gold hover:underline">
            {isSignUp ? "Sign in" : "Create an account"}
          </Link>
        </p>
      </div>
    </div>
  );
}
