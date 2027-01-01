// SPDX-License-Identifier: MIT OR Apache-2.0
import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "tests",
  testMatch: "*.spec.mjs",
  fullyParallel: true,
  use: { baseURL: "http://localhost:4173" },
  webServer: { command: "node tests/server.mjs", url: "http://localhost:4173/tests/page.html" },
  projects: [
    { name: "chromium", use: devices["Desktop Chrome"] },
    { name: "firefox", use: devices["Desktop Firefox"] },
    { name: "webkit", use: devices["Desktop Safari"] },
  ],
});
