import { describe, it, expect, vi } from "vitest";
import { chargeUser, type BillingResult } from "./billing";

describe("chargeUser", () => {
  it("returns success when billing API approves", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: () => Promise.resolve({ success: true }),
    });

    const result = await chargeUser({
      userId: "user-123",
      apiKey: "sk-test-key",
      priceUsdt: 0.02,
      skillName: "test-skill",
      fetchFn: mockFetch,
    });

    expect(result.success).toBe(true);
    expect(mockFetch).toHaveBeenCalledWith(
      "https://skillpay.me/api/billing/charge",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({
          Authorization: "Bearer sk-test-key",
        }),
      })
    );
  });

  it("returns payment_url when user has insufficient balance", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: () =>
        Promise.resolve({
          success: false,
          payment_url: "https://skillpay.me/pay/abc123",
        }),
    });

    const result = await chargeUser({
      userId: "user-456",
      apiKey: "sk-test-key",
      priceUsdt: 0.05,
      skillName: "test-skill",
      fetchFn: mockFetch,
    });

    expect(result.success).toBe(false);
    expect(result.payment_url).toBe("https://skillpay.me/pay/abc123");
  });

  it("returns error when billing API is unreachable", async () => {
    const mockFetch = vi.fn().mockRejectedValue(new Error("Network error"));

    const result = await chargeUser({
      userId: "user-789",
      apiKey: "sk-test-key",
      priceUsdt: 0.02,
      skillName: "test-skill",
      fetchFn: mockFetch,
    });

    expect(result.success).toBe(false);
    expect(result.error).toContain("Network error");
  });
});
