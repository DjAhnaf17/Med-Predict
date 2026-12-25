This is a [Next.js](https://nextjs.org) project bootstrapped with [`create-next-app`](https://nextjs.org/docs/app/api-reference/cli/create-next-app).

## Getting Started

First, run the development server:

```bash
npm run dev
# or
yarn dev
# or
pnpm dev
# or
bun dev
```

Open [http://localhost:3000](http://localhost:3000) with your browser to see the result.

You can start editing the page by modifying `app/page.tsx`. The page auto-updates as you edit the file.

This project uses [`next/font`](https://nextjs.org/docs/app/building-your-application/optimizing/fonts) to automatically optimize and load [Geist](https://vercel.com/font), a new font family for Vercel.

## Learn More

To learn more about Next.js, take a look at the following resources:

- [Next.js Documentation](https://nextjs.org/docs) - learn about Next.js features and API.
- [Learn Next.js](https://nextjs.org/learn) - an interactive Next.js tutorial.

You can check out [the Next.js GitHub repository](https://github.com/vercel/next.js) - your feedback and contributions are welcome!

## Deploy on Vercel

The easiest way to deploy your Next.js app is to use the [Vercel Platform](https://vercel.com/new?utm_medium=default-template&filter=next.js&utm_source=create-next-app&utm_campaign=create-next-app-readme) from the creators of Next.js.

Check out our [Next.js deployment documentation](https://nextjs.org/docs/app/building-your-application/deploying) for more details.

## Doctor access and patient appointments

Use fictional information for testing. Apply migrations with
`npx prisma migrate deploy` and regenerate with `npx prisma generate`.
Restart the Next.js server after changing the Prisma schema.

1. Register a separate account for each doctor. Registration creates a patient
   account and cannot grant clinical access. Independently verify ownership,
   identity and credentials before approving any account.
2. In the admin panel, edit the account, select DOCTOR and enter its specialty.
   On a local installation without an admin, a trusted operator can run this
   from frontend, replacing the address and specialty with verified values.

   ```sh
   node scripts/approve-doctor.mjs doctor@example.com "General Medicine"
   ```

   Approval ends existing sessions. Sign in at /doctor/login.
3. From a separate patient session, use Dashboard → Appointments. Choose a
   doctor and a future 30-minute slot in the browser's local time. Attach a
   saved report with consent when requesting or before the doctor completes
   the visit. Sharing gives the selected doctor access immediately. Cancelling
   or declining unlinks the report. Existing administrator access to saved
   reports remains unchanged.
4. The doctor can accept or decline individual requests. Accepting declines
   other requests for the same slot. Sending a recommendation completes the
   appointment. The patient sees it under Appointments on refresh or window
   focus. Recommendations stay in the app. There is no external delivery,
   availability calendar, or video consultation.

Demo directory bookings use separate data. They never grant access to reports.
