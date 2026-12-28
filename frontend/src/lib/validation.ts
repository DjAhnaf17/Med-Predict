import { z } from "zod";

export const loginSchema = z.object({
  doctor: z.boolean().optional(),
  email: z
    .string()
    .trim()
    .min(1, "Email is required.")
    .email("Enter a valid email address.")
    .transform((val) => val.toLowerCase()),
  password: z.string().min(1, "Password is required."),
});

export const registerSchema = z
  .object({
    portal: z.enum(["patient","doctor"]).default("patient"),
    specialty: z.string().trim().min(2,"Enter your medical specialty.").max(80).optional(),
    fullName: z
      .string()
      .trim()
      .min(2, "Full name must be at least 2 characters.")
      .max(80, "Full name is too long."),
    email: z
      .string()
      .trim()
      .min(1, "Email is required.")
      .email("Enter a valid email address.")
      .transform((val) => val.toLowerCase()),
    password: z
      .string()
      .min(8, "Password must be at least 8 characters.")
      .max(128, "Password is too long.")
      .regex(/[A-Z]/, "Include at least one uppercase letter.")
      .regex(/[0-9]/, "Include at least one number.")
      .regex(/[^A-Za-z0-9]/, "Include at least one symbol."),
    confirmPassword: z.string().min(1, "Please confirm your password."),
    acceptedConsent: z.boolean().refine((val) => val === true, {
      message: "Please acknowledge the educational triage notice to continue.",
    }),
  })
  .strict()
  .refine((data) => (data.portal === "doctor") === !!data.specialty, {
    path: ["specialty"],
    message: "A specialty is required for doctor registration only.",
  })
  .refine((data) => data.password === data.confirmPassword, {
    path: ["confirmPassword"],
    message: "Passwords do not match.",
  });

export type LoginInput = z.infer<typeof loginSchema>;
export type RegisterInput = z.infer<typeof registerSchema>;

export interface PasswordStrength {
  score: 0 | 1 | 2 | 3 | 4;
  label: "Weak" | "Fair" | "Good" | "Strong";
  checks: {
    length: boolean;
    uppercase: boolean;
    number: boolean;
    symbol: boolean;
  };
}

export function evaluatePasswordStrength(password: string): PasswordStrength {
  const checks = {
    length: password.length >= 8,
    uppercase: /[A-Z]/.test(password),
    number: /[0-9]/.test(password),
    symbol: /[^A-Za-z0-9]/.test(password),
  };

  const count = Object.values(checks).filter(Boolean).length;
  const score = Math.min(4, count) as 0 | 1 | 2 | 3 | 4;
  const label =
    score <= 1 ? "Weak" : score === 2 ? "Fair" : score === 3 ? "Good" : "Strong";

  return { score, label, checks };
}
