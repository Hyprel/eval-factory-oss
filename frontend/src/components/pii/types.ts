// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// How each PII type reads on screen: a short name, an icon, and its group's tint in the preview.
import {
  Banknote, Briefcase, Building2, Cake, Calendar, Car, ClipboardList, CreditCard, FileText, Fingerprint, Globe, Hash, HeartPulse, IdCard,
  KeyRound, Landmark, Mail, Map, MapPin, Phone, Shield, User, Wallet, Wrench, type LucideIcon,
} from "lucide-react";

const TYPES: Record<string, [string, LucideIcon]> = {
  PERSON: ["Person", User], DOB: ["Date of birth", Cake], AGE: ["Age", Calendar],
  AADHAAR: ["Aadhaar", Fingerprint], PAN: ["PAN", IdCard], PASSPORT: ["Passport", Globe], VOTER_ID: ["Voter ID", IdCard],
  DL_NUMBER: ["Driving licence", IdCard], GSTIN: ["GSTIN", FileText], CKYC: ["CKYC", FileText],
  PHONE: ["Phone", Phone], EMAIL: ["Email", Mail], ADDRESS: ["Address", MapPin], PINCODE: ["PIN code", Hash], IP_ADDRESS: ["IP address", Globe], LOCATION: ["City / state", Map],
  BANK_ACCOUNT: ["Bank account", Landmark], IFSC: ["IFSC", Landmark], INCOME: ["Income", Banknote], UPI: ["UPI ID", Wallet], CARD: ["Card", CreditCard], SECRET: ["OTP / PIN", KeyRound],
  POLICY_NO: ["Policy no.", Shield], CLAIM_NO: ["Claim no.", ClipboardList], CUSTOMER_ID: ["Customer ID", Hash], AGENT_ID: ["Agent code", Briefcase],
  HEALTH: ["Medical", HeartPulse], PROVIDER: ["Hospital / clinic", Building2],
  VEHICLE_REG: ["Vehicle plate", Car], VEHICLE_ID: ["Chassis / engine", Wrench],
};

const TINTS: Record<string, string> = {
  Identity: "border-sky-200 bg-sky-50",
  "Government ID": "border-amber-200 bg-amber-50",
  Contact: "border-emerald-200 bg-emerald-50",
  Financial: "border-purple-500/30 bg-purple-500/10",
  Insurance: "border-accent-200 bg-accent-50",
  Health: "border-red-200 bg-red-50",
  Vehicle: "border-teal-500/30 bg-teal-500/10",
};

export function typeLabel(name: string): string {
  return TYPES[name]?.[0] ?? name.split("_").map((w) => w.charAt(0) + w.slice(1).toLowerCase()).join(" ");
}

export const typeIcon = (name: string): LucideIcon => TYPES[name]?.[1] ?? Hash;

export const groupTint = (group: string | undefined): string => TINTS[group ?? ""] ?? "border-line bg-zinc-100";
