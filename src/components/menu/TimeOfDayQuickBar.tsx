"use client";

import React from "react";
import { useTranslations } from "use-intl/react";
import { Icon } from "@/components/ui/icons/Icon";
import type { IconName } from "@/components/ui/icons/registry";
import {
  TIME_OF_DAY_HOURS,
  TIME_OF_DAY_LABELS,
  TIME_OF_DAY_PRESETS,
  type SessionConditions,
  type TimeOfDayId,
} from "@/lib/sim/weather";

const TIME_OF_DAY_ICONS: Record<TimeOfDayId, IconName> = {
  dawn: "dawn",
  morning: "day",
  noon: "day",
  midday: "day",
  afternoon: "day",
  golden_hour: "goldenHour",
  dusk: "dusk",
  night: "night",
};

const clock = (h: number) => {
  const m = Math.round(h * 60) % (24 * 60);
  return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
};

/**
 * One-tap time-of-day strip on the /play main menu (and the panel rail): the same presets as Conditions > Time of day,
 * so the lighting can be changed for any circuit without opening a panel. Each pick is saved with the player's
 * conditions (persisted locally) and applies to the session on track at once.
 */
export const TimeOfDayQuickBar: React.FC<{
  conditions: SessionConditions;
  trackTimeOfDay?: TimeOfDayId;
  onChangeConditions: (next: SessionConditions) => void;
  /** A race / time trial whose time of day is held: the strip is shown read-only */
  held?: boolean;
  className?: string;
}> = ({ conditions, trackTimeOfDay, onChangeConditions, held = false, className = "" }) => {
  const tx = useTranslations("menu.conditions");
  return (
    <div
      className={`flex min-w-0 flex-col gap-1.5 ${className}`}
      role="radiogroup"
      aria-label={tx("timeOfDayGroup")}
      data-time-of-day-quick=""
    >
      <span className="flex items-center gap-1.5 text-lc-caption font-semibold tracking-wide text-lc-slate uppercase">
        <Icon name="conditions" className="size-3.5" />
        {tx("timeOfDay")}
      </span>
      <div className="flex flex-wrap gap-1.5">
        {TIME_OF_DAY_PRESETS.map((id) => {
          const on = conditions.timeOfDay === id;
          return (
            <button
              key={id}
              type="button"
              role="radio"
              aria-checked={on}
              aria-label={`${TIME_OF_DAY_LABELS[id]} ${clock(TIME_OF_DAY_HOURS[id])}`}
              disabled={held}
              onClick={() => {
                if (!on) onChangeConditions({ ...conditions, timeOfDay: id });
              }}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-lc-caption font-semibold transition-colors disabled:opacity-50 ${
                on
                  ? "border-lc-volt bg-lc-volt text-lc-void"
                  : "border-lc-line bg-lc-void/55 text-lc-chalk hover:border-lc-volt/70 hover:text-lc-volt"
              }`}
            >
              <Icon name={TIME_OF_DAY_ICONS[id]} className="size-3.5" />
              <span>{TIME_OF_DAY_LABELS[id]}</span>
              <span className="lc-mono text-[0.6rem] opacity-70">{clock(TIME_OF_DAY_HOURS[id])}</span>
              {trackTimeOfDay === id ? <span aria-hidden className="text-[0.55rem] opacity-80">●</span> : null}
            </button>
          );
        })}
      </div>
    </div>
  );
};
