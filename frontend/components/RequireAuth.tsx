"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { BrandLoader } from "@/components/BrandLoader";
import { signInHref, useAuth } from "@/components/AuthProvider";

export function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!loading && !user) router.replace(signInHref());
  }, [loading, user, router]);

  if (loading || !user) {
    return (
      <div className="panel flex justify-center py-16">
        <BrandLoader label="Checking your account" size={48} />
      </div>
    );
  }
  return <>{children}</>;
}
