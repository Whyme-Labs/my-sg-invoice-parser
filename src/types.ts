export interface BillingResult {
  success: boolean;
  payment_url?: string;
  error?: string;
}

export interface ChargeParams {
  userId: string;
  apiKey: string;
  priceUsdt: number;
  skillName: string;
  fetchFn?: typeof fetch;
}

export interface SkillResponse<T = unknown> {
  success: boolean;
  data?: T;
  error?: string;
  payment_url?: string;
}
