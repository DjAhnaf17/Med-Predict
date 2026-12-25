-- CreateTable
CREATE TABLE "SymptomCheck" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "userId" TEXT NOT NULL,
    "symptoms" TEXT NOT NULL,
    "notes" TEXT NOT NULL DEFAULT '',
    "severity" TEXT NOT NULL DEFAULT 'mild',
    "topCondition" TEXT NOT NULL,
    "predictions" TEXT NOT NULL,
    "isEmergency" BOOLEAN NOT NULL DEFAULT false,
    "emergencyReason" TEXT,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "SymptomCheck_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User" ("id") ON DELETE CASCADE ON UPDATE CASCADE
);

-- CreateIndex
CREATE INDEX "SymptomCheck_userId_createdAt_idx" ON "SymptomCheck"("userId", "createdAt");
