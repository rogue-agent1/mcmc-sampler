#!/usr/bin/env python3
"""mcmc_sampler - Metropolis-Hastings and Gibbs sampling."""
import sys, argparse, math, random, json

def metropolis_hastings(log_target, proposal, x0, n_samples=10000, burn_in=1000):
    samples = []; x = x0; accepted = 0
    for i in range(n_samples + burn_in):
        x_new = proposal(x)
        log_alpha = log_target(x_new) - log_target(x)
        if math.log(random.random()) < log_alpha:
            x = x_new; accepted += 1
        if i >= burn_in: samples.append(x)
    return samples, accepted / (n_samples + burn_in)

def gibbs_2d(cond_x, cond_y, x0, y0, n_samples=10000, burn_in=1000):
    samples = []; x, y = x0, y0
    for i in range(n_samples + burn_in):
        x = cond_x(y); y = cond_y(x)
        if i >= burn_in: samples.append((x, y))
    return samples

def stats(samples):
    n = len(samples); mean = sum(samples)/n
    var = sum((x-mean)**2 for x in samples)/(n-1)
    s = sorted(samples)
    return {"mean": round(mean,4), "std": round(math.sqrt(var),4),
            "median": round(s[n//2],4), "q25": round(s[n//4],4), "q75": round(s[3*n//4],4)}

def ess(samples):
    n = len(samples); mean = sum(samples)/n
    var = sum((x-mean)**2 for x in samples)/n
    if var < 1e-15: return n
    rho_sum = 0
    for lag in range(1, min(n//2, 500)):
        rho = sum((samples[i]-mean)*(samples[i+lag]-mean) for i in range(n-lag))/(n*var)
        if rho < 0.05: break
        rho_sum += rho
    return round(n / (1 + 2*rho_sum))

def main():
    p = argparse.ArgumentParser(description="MCMC sampler")
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo:
        print("=== MH: Normal(3, 2) ===")
        log_normal = lambda x: -0.5*((x-3)/2)**2
        proposal = lambda x: x + random.gauss(0, 1)
        samples, rate = metropolis_hastings(log_normal, proposal, 0)
        print(f"Stats: {stats(samples)}")
        print(f"Accept rate: {rate:.3f}, ESS: {ess(samples)}")
        print("\n=== Gibbs: Bivariate Normal ===")
        rho = 0.8
        cond_x = lambda y: random.gauss(rho*y, math.sqrt(1-rho**2))
        cond_y = lambda x: random.gauss(rho*x, math.sqrt(1-rho**2))
        samples_2d = gibbs_2d(cond_x, cond_y, 0, 0)
        xs = [s[0] for s in samples_2d]; ys = [s[1] for s in samples_2d]
        print(f"X: {stats(xs)}"); print(f"Y: {stats(ys)}")
        corr = sum((x-sum(xs)/len(xs))*(y-sum(ys)/len(ys)) for x,y in samples_2d) / (len(samples_2d) * math.sqrt(sum((x-sum(xs)/len(xs))**2 for x in xs)/len(xs) * sum((y-sum(ys)/len(ys))**2 for y in ys)/len(ys)))
        print(f"Correlation: {corr:.4f} (target: {rho})")
    else: p.print_help()
if __name__ == "__main__": main()
