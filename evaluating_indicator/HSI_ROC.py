import util
from sklearn import metrics
import numpy as np
import matplotlib.pyplot as plt

def plot_ROC(resultall, test_labels, name):
    resultall = np.reshape(resultall, (-1, 1))
    test_labels = np.reshape(test_labels, (-1, 1))
    fpr, tpr, thresholds = metrics.roc_curve(test_labels, resultall, pos_label=1)
    auc = "%.5f" % metrics.auc(fpr, tpr)
    print('%s_AUC: %s' % (name, auc))

    plt.semilogx(fpr, tpr, label=name)

    plt.xlim([1e-4, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right', facecolor='none', edgecolor='none')
    plt.title('ROC Curve')
    plt.show()

def standard(X):
    max_value = np.max(X)
    min_value = np.min(X)
    if max_value == min_value:
        return X
    return (X - min_value) / (max_value - min_value)

def cal_pdpf(result, GT):
    BKG = np.where(GT == 0)[0]
    g_result = np.where(GT == 1)[0]
    d_result = np.where(result.ravel() == 1)[0]
    PD = len(np.intersect1d(d_result, g_result)) / len(g_result)
    PF = len(np.intersect1d(d_result, BKG)) / len(BKG)
    return PD, PF

def plot_ROC3d(resultall, test_labels, name, linestyle, color):
    resultall = np.reshape(resultall, (-1, 1))
    test_labels = np.reshape(test_labels, (-1, 1))
    fpr, tpr, thresholds = metrics.roc_curve(test_labels, resultall, pos_label=1)

    valid_indices = np.logical_not(np.isinf(thresholds))
    fpr = fpr[valid_indices]
    tpr = tpr[valid_indices]
    thresholds = thresholds[valid_indices]

    thresholds = standard(thresholds)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    plt.plot(fpr, thresholds, tpr, label=name, linestyle=linestyle, color=color)

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_zlim([0, 1])

    ax.set_xticks(np.arange(0, 1, 0.2))
    ax.set_yticks(np.arange(0, 1, 0.2))
    ax.set_zticks(np.arange(0, 1, 0.2))

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('τ')
    ax.set_zlabel('True Positive Rate')
    plt.gca().invert_yaxis()

    plt.legend(loc='lower right', facecolor='none', edgecolor='none')
    plt.title('3dROC Curve')

def plot_tau_Pd(resultall, test_labels, name, linestyle, color):
    resultall = np.reshape(resultall, (-1, 1))
    test_labels = np.reshape(test_labels, (-1, 1))
    fpr, tpr, thresholds = metrics.roc_curve(test_labels, resultall, pos_label=1)

    valid_indices = np.logical_not(np.isinf(thresholds))
    fpr = fpr[valid_indices]
    tpr = tpr[valid_indices]
    thresholds = thresholds[valid_indices]
    thresholds = standard(thresholds)

    fig = plt.figure()
    ax = fig.add_subplot()

    plt.plot(thresholds, tpr, label=name, linestyle=linestyle, color=color)

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    ax.set_xticks(np.arange(0, 1, 0.2))
    ax.set_yticks(np.arange(0, 1, 0.1))
    plt.grid(linestyle='-')

    ax.set_xlabel('τ')
    ax.set_ylabel(r'Probability of Detection ($P_{D}$)')

    plt.legend(loc='upper right', facecolor='none', edgecolor='none')

def plot_tau_Pf(resultall, test_labels, name, linestyle, color):
    resultall = np.reshape(resultall, (-1, 1))
    test_labels = np.reshape(test_labels, (-1, 1))
    fpr, tpr, thresholds = metrics.roc_curve(test_labels, resultall, pos_label=1)

    valid_indices = np.logical_not(np.isinf(thresholds))
    fpr = fpr[valid_indices]
    tpr = tpr[valid_indices]
    thresholds = thresholds[valid_indices]
    thresholds = standard(thresholds)

    fig = plt.figure()
    ax = fig.add_subplot()

    plt.plot(thresholds, fpr, label=name, linestyle=linestyle, color=color)

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    ax.set_xticks(np.arange(0, 1, 0.2))
    ax.set_yticks(np.arange(0, 1, 0.1))
    plt.grid(linestyle='-')

    ax.set_xlabel('τ')
    ax.set_ylabel(r'False Alarm Rate (($P_{F}$)')

    plt.legend(loc='upper right', facecolor='none', edgecolor='none')

def plot_3DROC(det_map, GT, detec_label, mode_eq):
    num_map = det_map.shape[1]

    for i in range(num_map):
        det_map[:, i] = (det_map[:, i] - np.min(det_map[:, i])) / (np.max(det_map[:, i]) - np.min(det_map[:, i]))

    tau2 = np.sort(det_map, axis=0)[::-1]
    PD2 = np.zeros((det_map.shape[0], num_map))
    PF2 = np.zeros((det_map.shape[0], num_map))
    for k in range(num_map):
        for i in range(det_map.shape[0]):
            map = det_map[:, k].copy()
            if mode_eq == 1:
                map[det_map[:, k] >= tau2[i, k]] = 1
                map[det_map[:, k] < tau2[i, k]] = 0
            else:
                map[det_map[:, k] > tau2[i, k]] = 1
                map[det_map[:, k] <= tau2[i, k]] = 0
            PD2[i, k], PF2[i, k] = cal_pdpf(map, GT)

    a21 = np.min(PD2[0, :])
    a20 = np.max(np.max(PD2))
    b21 = np.min(PF2[0, :])
    b20 = np.max(np.max(PF2))

    PD2nor = (PD2 - a21) / (a20 - a21)
    PF2nor = (PF2 - b21) / (b20 - b21)

    plt.figure()
    plt.plot(PF2nor, PD2nor, linewidth=2)
    plt.xlim([1e-5, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Normalized False Alarm Rate (P_F)')
    plt.ylabel('Normalized Probability of Detection (P_D)')
    plt.grid(True)
    plt.legend(detec_label, loc='best')
    plt.show()

    plt.figure()
    for i in range(num_map):
        plt.plot(tau2[:, i], PD2nor[:, i], linewidth=2)
    plt.axis([0, 1, 0, 1])
    plt.xticks(np.arange(0, 1.2, 0.2))
    plt.yticks(np.arange(0, 1.2, 0.2))
    plt.xlabel('τ')
    plt.ylabel('Normalized Probability of Detection (P_D)')
    plt.grid(True)
    plt.legend(detec_label, loc='best')
    plt.show()

    plt.figure()
    for i in range(num_map):
        plt.plot(tau2[:, i], PF2nor[:, i], linewidth=2)
    plt.axis([0, 1, 0, 1])
    plt.xticks(np.arange(0, 1.2, 0.2))
    plt.yticks(np.arange(0, 1.2, 0.2))
    plt.xlabel('τ')
    plt.ylabel('Normalized False Alarm Rate (P_F)')
    plt.grid(True)
    plt.legend(detec_label, loc='best')
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    for i in range(num_map):
        ax.plot(PF2nor[:, i], tau2[:, i], PD2nor[:, i], linewidth=2)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_zlim([0, 1])
    ax.set_xticks(np.arange(0, 1, 0.2))
    ax.set_yticks(np.arange(0, 1, 0.2))
    ax.set_zticks(np.arange(0, 1, 0.2))
    ax.set_xlabel('Normalized False Alarm Rate (P_F)')
    ax.set_ylabel('τ')
    ax.set_zlabel('Normalized Probability of Detection (P_D)')
    ax.grid(True)
    plt.legend(detec_label, loc='best')
    plt.gca().invert_yaxis()
    plt.show()



