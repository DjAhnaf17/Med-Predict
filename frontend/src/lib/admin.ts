import { getCurrentUser, type SafeUser } from "./auth";
import { prisma } from "./prisma";

export async function requireAdmin(): Promise<SafeUser | null> {
  const user = await getCurrentUser();
  if (!user || user.role !== "ADMIN") {
    return null;
  }
  return user;
}

export async function logAdminAction(params: {
  admin: SafeUser;
  action: string;
  targetType: "PATIENT" | "REPORT" | "APPOINTMENT";
  targetId: string;
  summary: string;
}): Promise<void> {
  try {
    await prisma.adminAuditLog.create({
      data: {
        actorId: params.admin.id,
        actorEmail: params.admin.email,
        action: params.action,
        targetType: params.targetType,
        targetId: params.targetId,
        summary: params.summary,
      },
    });
  } catch (err) {
    console.error("[audit-log] Failed to write log:", err);
  }
}
