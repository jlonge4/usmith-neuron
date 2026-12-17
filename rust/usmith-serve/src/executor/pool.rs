//! Persistent per-rank threads for TP steps.
//!
//! Each TP call executes one NEFF on every rank at the same time. Spawning a scoped thread per rank per
//! call costs a thread create and join on every step; this pool keeps `n - 1` workers alive and runs the
//! first job on the calling thread. `run` blocks until every job has finished, so a job may use pointers
//! that stay valid for the duration of the call.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use anyhow::{Result, bail};

pub type Job = Box<dyn FnOnce() -> Result<()> + Send>;

pub struct RankPool {
    jobs: Vec<Sender<Job>>,
    done: Receiver<(usize, Result<()>)>,
    workers: Vec<JoinHandle<()>>,
}

impl RankPool {
    /// A pool for `n` concurrent jobs per call (`n - 1` worker threads).
    pub fn new(n: usize) -> Self {
        let (done_tx, done) = channel();
        let mut jobs = Vec::new();
        let mut workers = Vec::new();
        for w in 1..n {
            let (tx, rx) = channel::<Job>();
            let done_tx: Sender<(usize, Result<()>)> = done_tx.clone();
            workers.push(
                std::thread::Builder::new()
                    .name(format!("rank{w}"))
                    .spawn(move || {
                        while let Ok(job) = rx.recv() {
                            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
                                .unwrap_or_else(|_| Err(anyhow::anyhow!("rank job panicked")));
                            if done_tx.send((w, r)).is_err() {
                                break;
                            }
                        }
                    })
                    .expect("spawning rank thread"),
            );
            jobs.push(tx);
        }
        RankPool { jobs, done, workers }
    }

    /// Run one job per rank concurrently (job 0 on this thread); returns each rank's result in rank order.
    pub fn run(&self, mut jobs: Vec<Job>) -> Vec<Result<()>> {
        assert!(
            !jobs.is_empty() && jobs.len() <= self.jobs.len() + 1,
            "{} jobs for a pool of {}",
            jobs.len(),
            self.jobs.len() + 1
        );
        let rest = jobs.split_off(1);
        let sent = rest.len();
        let mut results: Vec<Result<()>> = (0..=sent).map(|_| Ok(())).collect();
        let mut lost = Vec::new();
        for (w, job) in rest.into_iter().enumerate() {
            if self.jobs[w].send(job).is_err() {
                lost.push(w + 1);
            }
        }
        results[0] = jobs.pop().unwrap()();
        for _ in 0..sent - lost.len() {
            match self.done.recv() {
                Ok((w, r)) => results[w] = r,
                Err(_) => break,
            }
        }
        for w in lost {
            results[w] = Err(anyhow::anyhow!("rank thread {w} is gone"));
        }
        results
    }
}

impl Drop for RankPool {
    fn drop(&mut self) {
        self.jobs.clear(); // closes every channel; workers leave their loop
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

struct FnPtr(*const (dyn Fn(usize) -> Result<()> + Sync));
// SAFETY: the pointee is Sync and `each_rank` blocks until every job using it has finished.
unsafe impl Send for FnPtr {}

/// Run `f(r)` for every rank `r < n` concurrently: on the pool's threads when there is one (job 0 on this
/// thread), else in order on this thread. Returns only after every call finished; results in rank order.
pub fn each_rank(pool: Option<&RankPool>, n: usize, f: &(dyn Fn(usize) -> Result<()> + Sync)) -> Vec<Result<()>> {
    match pool {
        Some(pool) if n > 1 => {
            // SAFETY (lifetime erased): `run` returns only after every job finished, while `f` is borrowed
            let f: &'static (dyn Fn(usize) -> Result<()> + Sync) = unsafe { std::mem::transmute(f) };
            let jobs: Vec<Job> = (0..n)
                .map(|r| {
                    let p = FnPtr(f as *const _);
                    Box::new(move || {
                        let p = p;
                        unsafe { (*p.0)(r) }
                    }) as Job
                })
                .collect();
            pool.run(jobs)
        }
        _ => (0..n).map(f).collect(),
    }
}

/// Collect per-rank results into one error naming the first failing rank.
pub fn first_error(results: Vec<Result<()>>) -> Result<()> {
    for (r, res) in results.into_iter().enumerate() {
        if let Err(e) = res {
            bail!("rank {r}: {e:#}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn runs_every_job_once_per_call_and_reports_errors_by_rank() {
        let pool = RankPool::new(4);
        let hits = Arc::new(AtomicUsize::new(0));
        for _ in 0..100 {
            let jobs: Vec<Job> = (0..4)
                .map(|_| {
                    let h = hits.clone();
                    Box::new(move || {
                        h.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    }) as Job
                })
                .collect();
            assert!(pool.run(jobs).iter().all(|r| r.is_ok()));
        }
        assert_eq!(hits.load(Ordering::SeqCst), 400);
        let jobs: Vec<Job> = (0..4)
            .map(|r| Box::new(move || if r == 2 { bail!("boom") } else { Ok(()) }) as Job)
            .collect();
        let res = pool.run(jobs);
        assert!(res[2].is_err() && res[0].is_ok() && res[1].is_ok() && res[3].is_ok());
        let jobs: Vec<Job> = (0..4)
            .map(|r| Box::new(move || if r == 3 { panic!("x") } else { Ok(()) }) as Job)
            .collect();
        assert!(pool.run(jobs)[3].is_err());
        // the panicked worker keeps serving
        let jobs: Vec<Job> = (0..4).map(|_| Box::new(|| Ok(())) as Job).collect();
        assert!(first_error(pool.run(jobs)).is_ok());
    }

    #[test]
    fn each_rank_runs_every_rank_concurrently_and_inline_without_a_pool() {
        let pool = RankPool::new(4);
        let b = std::sync::Barrier::new(4);
        let hits = AtomicUsize::new(0);
        let f = |r: usize| {
            b.wait(); // deadlocks unless all four run at once
            hits.fetch_add(r + 1, Ordering::SeqCst);
            if r == 2 { bail!("boom") } else { Ok(()) }
        };
        let res = each_rank(Some(&pool), 4, &f);
        assert_eq!(hits.load(Ordering::SeqCst), 10);
        assert!(res[2].is_err() && res[0].is_ok() && res[3].is_ok());
        let seen = std::sync::Mutex::new(Vec::new());
        let g = |r: usize| {
            seen.lock().unwrap().push(r);
            Ok(())
        };
        assert!(first_error(each_rank(None, 3, &g)).is_ok());
        assert_eq!(*seen.lock().unwrap(), vec![0, 1, 2]);
    }

    #[test]
    fn jobs_run_concurrently() {
        // every job waits for all four to arrive: deadlocks if the pool ran them one after another
        let pool = RankPool::new(4);
        let b = Arc::new(std::sync::Barrier::new(4));
        let jobs: Vec<Job> = (0..4)
            .map(|_| {
                let b = b.clone();
                Box::new(move || {
                    b.wait();
                    Ok(())
                }) as Job
            })
            .collect();
        assert!(first_error(pool.run(jobs)).is_ok());
    }
}
