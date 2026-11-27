"""Train four-landmark fusion with past observations and explicit missing-view masks."""
from benchmark import folder, standing, root, observations
import json
import numpy as np


def inputs(views, delays, present):
    times = np.arange(len(views[0]))
    columns = []
    for pixels, lag, available in zip(views, delays, present):
        available = available & (times >= lag)
        past = pixels[np.maximum(times - lag, 0)].reshape(len(times), 8) / 320
        columns.extend((past * available[:, None], available[:, None], (available * lag)[:, None] / 4))
    return np.column_stack(columns)


def predict_views(video, trial, model):
    return [((x - model['mean']) @ model['coef'] + model['intercept']).reshape(-1, 4, 2)
            for _, x, _ in observations(video, trial)]


def truth(trial):
    with np.load(trial / 'motion.npz') as data:
        return data['positions_y_up'][:, [16, 17, 20, 21]]


def main():
    rng = np.random.default_rng(261125)
    features, targets, selections = [], [], []
    with np.load(folder / 'weights.npz') as model:
        for skill in ('raise-left', 'raise-right'):
            trial = standing / skill / 'standing-controller'
            views = predict_views(root / f'site/6/{skill}-synchronized.mp4', trial, model)
            y = truth(trial).reshape(len(views[0]), 12)
            for delay in range(5):
                for delayed in (0, 1):
                    lags = [0, 0]
                    lags[delayed] = delay
                    for subset in ((1, 1), (1, 0), (0, 1)):
                        present = rng.random((2, len(y))) >= 0.02
                        present &= np.asarray(subset, dtype=bool)[:, None]
                        x = inputs(views, lags, present)
                        valid = (x[:,8] + x[:,18]) > 0
                        frame = np.flatnonzero(valid)
                        indices = np.where(x[valid][:, [8, 18]] > 0, frame[:, None] - np.array(lags), -1)
                        selections.append(np.column_stack((np.full(len(frame), int(skill == "raise-right")), frame, indices)))
                        features.append(x[valid])
                        targets.append(y[valid])
    x, y = np.concatenate(features), np.concatenate(targets)
    np.savez_compressed(folder / "fusion-training-rows.npz", features=x, targets_y_up_m=y,
                        source_target_front_oblique_indices=np.concatenate(selections),
                        sources=np.array(["raise-left", "raise-right"]))
    mean, intercept = x.mean(0), y.mean(0)
    x -= mean
    coef = np.linalg.solve(x.T @ x + 0.01 * np.eye(x.shape[1]), x.T @ (y-intercept))
    np.savez(folder/'fusion-weights.npz', coef=coef, mean=mean, intercept=intercept)
    test = standing/'held-out-raises/raise-right/standing-controller-50hz-d450-world-arms2x'
    y = truth(test)
    with np.load(folder/'right-raise-predictions.npz') as saved:
        views = [saved[c] for c in ('front', 'oblique')]
    results = {}
    for name, subset in [('paired',(1,1)),('front',(1,0)),('oblique',(0,1))]:
        x = inputs(views, [0,0], np.broadcast_to(np.array(subset)[:,None], (2,len(y))))
        pose = ((x-mean) @ coef + intercept).reshape(y.shape)
        results[name] = dict(wrist_mean_error_m=float(np.linalg.norm(pose[:,3]-y[:,3],axis=1).mean()),
                             peak_wrist_above_shoulder_m=float((pose[:,3,1]-pose[:,1,1]).max()))
    report=dict(training_rows=sum(map(len,targets)),seed=261125,drop_probability=0.02,
                training_lags_frames=list(range(5)),clean_test=results)
    (folder/'fusion-results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
