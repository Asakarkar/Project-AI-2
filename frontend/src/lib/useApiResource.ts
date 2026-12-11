import { useEffect, useRef, useState } from "react";
import { api, errorMessage } from "./api";
import { useDemoMode } from "./DemoMode";

export type Resource<T> = {
  data: T | null;
  loading: boolean;
  error: string | null;
};

export function useApiResource<T>(path: string, demoData?: T): Resource<T> {
  const { demoMode } = useDemoMode();
  const demoDataRef = useRef(demoData);
  demoDataRef.current = demoData;
  const [resource, setResource] = useState<Resource<T>>({
    data: null,
    loading: true,
    error: null,
  });

  useEffect(() => {
    let active = true;
    if (demoMode) {
      setResource({ data: demoDataRef.current ?? null, loading: false, error: null });
      return () => {
        active = false;
      };
    }
    setResource((current) => ({ ...current, loading: true, error: null }));
    api
      .get<T>(path)
      .then(({ data }) => {
        if (active) setResource({ data, loading: false, error: null });
      })
      .catch((error: unknown) => {
        if (active) {
          setResource({ data: null, loading: false, error: errorMessage(error) });
        }
      });
    return () => {
      active = false;
    };
  }, [demoMode, path]);

  return resource;
}
