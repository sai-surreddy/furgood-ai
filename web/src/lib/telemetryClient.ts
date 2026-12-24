"use client";

import type { TelemetrySnapshot } from "./types";

class BrowserTelemetryTracker {
  private sessionStartMs = 1766599970000;
  private interactionsCount = 0;
  private clickTimestamps: number[] = [];
  private pointerPositions: { x: number; y: number; t: number }[] = [];
  private maxScrollRatio = 0.25;
  private uploadedCustomOrSample = false;
  private recentShares5m = 0;
  private initialized = false;

  init() {
    if (this.initialized || typeof window === "undefined") return;
    this.initialized = true;
    this.sessionStartMs = Date.now();

    const onPointerMove = (e: PointerEvent) => {
      const now = Date.now();
      const last = this.pointerPositions[this.pointerPositions.length - 1];
      if (!last || now - last.t > 120) {
        this.pointerPositions.push({ x: Math.round(e.clientX), y: Math.round(e.clientY), t: now });
        if (this.pointerPositions.length > 40) this.pointerPositions.shift();
      }
    };

    const onClick = () => {
      this.interactionsCount += 1;
      this.clickTimestamps.push(Date.now());
      if (this.clickTimestamps.length > 24) this.clickTimestamps.shift();
    };

    const onScroll = () => {
      const doc = document.documentElement;
      const denom = Math.max(1, doc.scrollHeight - window.innerHeight);
      const ratio = Math.min(1, Math.max(0.15, window.scrollY / denom));
      if (ratio > this.maxScrollRatio) this.maxScrollRatio = ratio;
    };

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    window.addEventListener("click", onClick, { passive: true });
    window.addEventListener("scroll", onScroll, { passive: true });
  }

  markUploadOrInteraction() {
    this.uploadedCustomOrSample = true;
    this.interactionsCount += 1;
  }

  recordShare() {
    this.recentShares5m += 1;
  }

  snapshot(): TelemetrySnapshot {
    if (!this.initialized || typeof window === "undefined") {
      return {
        sessionStartMs: 1766599970000,
        referenceNowMs: 1766600000000,
        interactionsCount: 3,
        clickTimestamps: [],
        pointerPositions: [],
        maxScrollRatio: 0.35,
        uploadedCustomOrSample: true,
        webdriverDetected: false,
        timezoneOffsetMin: -480,
        recentShares5m: 0,
        deviceAccounts24h: 1,
        ipSessions1h: 1,
      };
    }

    const nav = typeof navigator !== "undefined" ? (navigator as Navigator & { webdriver?: boolean }) : null;
    return {
      sessionStartMs: this.sessionStartMs,
      referenceNowMs: Date.now(),
      interactionsCount: Math.max(1, this.interactionsCount),
      clickTimestamps: [...this.clickTimestamps],
      pointerPositions: [...this.pointerPositions],
      maxScrollRatio: this.maxScrollRatio,
      uploadedCustomOrSample: this.uploadedCustomOrSample,
      webdriverDetected: Boolean(nav?.webdriver),
      timezoneOffsetMin: new Date().getTimezoneOffset(),
      recentShares5m: this.recentShares5m,
      deviceAccounts24h: 1,
      ipSessions1h: 1,
    };
  }
}

export const liveTelemetry = new BrowserTelemetryTracker();
