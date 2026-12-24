# РГР №4 по теории вероятностей, вариант 8, сходимость случайных величин
#
# меряем концентрацию вещества, истинное значение theta = 1,5 мг/л, шум двух видов:
#   равномерный на (-0,02; 0,02) мг/л
#   экспоненциальный с lambda = 5, из которого вычли среднее 0,2 мг/л
#
# запуск: python rgr4.py, графики сохраняются в pdf в текущую папку
# нужны numpy >= 2.0, scipy, matplotlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

THETA = 1.5         # мг/л
C = 0.02            # полуширина равномерного шума, мг/л
LAM = 5.0           # л/мг
DELTA = 0.01        # допуск для среднего, мг/л

N_MAX = 10_000      # длина траектории
N_TRAJ = 1_000      # сколько траекторий усредняем
N_SAMPLES = 10_000  # сколько выборок в задаче 2
SIZES = (5, 20, 50, 200)
CHECKPOINTS = (1, 5, 10, 50, 100, 1000, 10000)

rng = np.random.default_rng(2026)


def noise_uniform(size):
    return rng.uniform(-C, C, size)


def noise_exp(size):
    return rng.exponential(1 / LAM, size) - 1 / LAM


# skew и kurt: асимметрия и эксцесс одного измерения
NOISE = {
    "uniform": {"gen": noise_uniform, "sigma": C / np.sqrt(3), "skew": 0, "kurt": -1.2,
                "name": "равномерный", "color": "#1f5fa8"},
    "exp": {"gen": noise_exp, "sigma": 1 / LAM, "skew": 2, "kurt": 6,
            "name": "экспоненциальный", "color": "#d1661f"},
}


def running_mean(x):
    return np.cumsum(x, axis=-1) / np.arange(1, x.shape[-1] + 1)


def save(fig, name):
    for ax in fig.axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{name}.pdf")
    plt.close(fig)


# задача 1: как выборочное среднее сходится к theta
def task1():
    n = np.arange(1, N_MAX + 1)
    paths = {}
    for key, d in NOISE.items():
        sigma = d["sigma"]
        paths[key] = running_mean(THETA + d["gen"](N_MAX))
        band = 1.96 * sigma / np.sqrt(n)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
        for ax, limit in zip(axes, (N_MAX, 200)):
            ax.plot(n[:limit], paths[key][:limit], color=d["color"], lw=1.2,
                    label="выборочное среднее")
            ax.plot(n[:limit], THETA + band[:limit], "k--", lw=0.8,
                    label=r"$\theta \pm 1{,}96\,\sigma/\sqrt{n}$")
            ax.plot(n[:limit], THETA - band[:limit], "k--", lw=0.8)
            ax.axhline(THETA, color="black", lw=1, label=r"$\theta = 1{,}5$ мг/л")
            ax.set_xlabel("$n$")
            ax.set_xlim(0, limit)
        axes[0].set_ylim(THETA - 0.35 * sigma, THETA + 0.35 * sigma)
        axes[1].set_ylim(THETA - 2.1 * sigma, THETA + 2.1 * sigma)
        axes[0].set_title(r"$n = 1, \ldots, 10000$")
        axes[1].set_title(r"начальный участок, $n \leq 200$")
        axes[0].set_ylabel("среднее, мг/л")
        axes[0].legend(fontsize=10.5)
        save(fig, f"mean_{key}")

    # оба шума рядом: слева в мг/л, справа в сигмах
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for key, d in NOISE.items():
        dev = paths[key] - THETA
        axes[0].semilogx(n, dev, color=d["color"], label=d["name"])
        axes[1].semilogx(n, dev / d["sigma"], color=d["color"], label=d["name"])
    axes[0].set_title("в мг/л")
    axes[1].set_title(r"в единицах своего $\sigma$")
    axes[0].set_ylabel(r"$\overline{X}_n - \theta$, мг/л")
    axes[1].set_ylabel(r"$(\overline{X}_n - \theta)/\sigma$")
    for ax in axes:
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("$n$ (логарифмическая шкала)")
        ax.set_xlim(1, N_MAX)
        ax.legend(fontsize=10.5)
    save(fig, "compare")

    print("Отклонение одной траектории, мг/л")
    for k in CHECKPOINTS:
        print(k, *(f"{paths[key][k - 1] - THETA:+.5f}" for key in NOISE))

    # по одной траектории мало что видно, поэтому берём N_TRAJ штук
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for key, d in NOISE.items():
        sigma = d["sigma"]
        err = running_mean(d["gen"]((N_TRAJ, N_MAX)))
        rms = np.sqrt(np.mean(err ** 2, axis=0))
        print(f"\n{key}: sigma = {sigma:.4f}")
        print("n, СКО модель, СКО теория")
        for k in CHECKPOINTS:
            print(k, f"{rms[k - 1]:.5f} {sigma / np.sqrt(k):.5f}")

        # последнее n, при котором среднее ещё вне допуска (0, если такого нет)
        out = np.abs(err) >= DELTA
        last = np.where(out.any(axis=1), N_MAX - out[:, ::-1].argmax(axis=1), 0)
        print("n стабилизации: медиана, 95%:", np.median(last + 1),
              np.quantile(last + 1, 0.95))
        print("n для P(|.|<delta) >= 0.95 (теория):",
              int(np.ceil((1.96 * sigma / DELTA) ** 2)))

        swing = np.ptp(err[:, :50], axis=1).mean()
        print("размах при n<=50, мг/л и в sigma:", f"{swing:.4f}", f"{swing / sigma:.3f}")

        ax.loglog(n, rms, color=d["color"], lw=2, label=f"{d['name']}, модель")
        ax.loglog(n, sigma / np.sqrt(n), "k--", lw=0.9,
                  label=r"теория $\sigma/\sqrt{n}$" if key == "exp" else None)
    ax.set_xlabel("$n$")
    ax.set_ylabel("СКО среднего, мг/л")
    ax.legend(fontsize=10.5)
    ax.set_xlim(1, N_MAX)
    save(fig, "rms")


# sup|F_n - Phi| для стандартизованного среднего, без моделирования
def exact_distance(key, n):
    z = np.linspace(-5, 5, 4001)
    if key == "exp":
        # сумма n экспоненциальных имеет гамма-распределение
        cdf = stats.gamma.cdf(n + z * np.sqrt(n), a=n)
    else:
        # для равномерного обращаем характеристическую функцию
        t = np.linspace(1e-6, 60, 12001)
        phi = np.sinc(np.sqrt(3 / n) * t / np.pi) ** n
        cdf = np.array([0.5 + np.trapezoid(np.sin(t * x) / t * phi, t) / np.pi
                        for x in z])
    return np.max(np.abs(cdf - stats.norm.cdf(z)))


# задача 2: насколько распределение средней ошибки близко к нормальному
def task2():
    print("\nn, асимметрия (теория), эксцесс (теория), D выборочное, D точное")
    for key, d in NOISE.items():
        print(key)
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
        for ax, n in zip(axes.flat, SIZES):
            means = d["gen"]((N_SAMPLES, n)).mean(axis=1)
            s = d["sigma"] / np.sqrt(n)
            edge = 4.2 * s
            x = np.linspace(-edge, edge, 400)
            ax.hist(means, bins=60, range=(-edge, edge), density=True,
                    color=d["color"], alpha=0.55, label="гистограмма")
            ax.plot(x, stats.norm.pdf(x, 0, s), "k", lw=1.6,
                    label=r"$N(0,\ \sigma^2/n)$")
            ax.set_title(f"$n = {n}$")
            ax.set_xlabel("усреднённая ошибка, мг/л")
            ax.set_xlim(-edge, edge)
            ax.locator_params(axis="x", nbins=5)
            print(n, f"{means.mean():+.5f} {means.std():.5f} {s:.5f} |",
                  f"{stats.skew(means):+.3f} ({d['skew'] / np.sqrt(n):.3f})",
                  f"{stats.kurtosis(means):+.3f} ({d['kurt'] / n:+.3f})",
                  f"{stats.kstest(means / s, 'norm').statistic:.4f}",
                  f"{exact_distance(key, n):.5f}")
        axes[0, 0].legend(fontsize=10.5)
        axes[0, 0].set_ylabel("плотность")
        axes[1, 0].set_ylabel("плотность")
        save(fig, f"hist_{key}")

    grid = np.unique(np.geomspace(2, 200, 25).astype(int))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for key, d in NOISE.items():
        ax.loglog(grid, [exact_distance(key, n) for n in grid], "o-", ms=3.5,
                  color=d["color"], label=d["name"])
    ax.set_xlabel("$n$")
    ax.set_ylabel(r"$D_n = \sup|F_n - F_{N(0,1)}|$")
    ax.legend(fontsize=10.5)
    save(fig, "distance")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    task1()
    task2()
