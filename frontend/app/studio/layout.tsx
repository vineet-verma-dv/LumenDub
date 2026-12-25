import { RequireAuth } from "@/components/RequireAuth";

export default function StudioLayout({ children }: { children: React.ReactNode }) {
  return <RequireAuth>{children}</RequireAuth>;
}
