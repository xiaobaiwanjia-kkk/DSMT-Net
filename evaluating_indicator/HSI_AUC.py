import util
from sklearn import metrics
import numpy as np

# 计算auc
def cal_auc(detec_result,mask):
    detection_map = util.tensor_to_numpy(detec_result)
    detection_map = util.standard(detection_map)
    detection_map = np.clip(detection_map, 0, 1)
    gt = util.tensor_to_numpy(mask)
    y_l = np.reshape(gt, [-1, 1], order='F')
    y_p = np.reshape(detection_map, [-1, 1], order='F')
    fpr, tpr, threshold = metrics.roc_curve(y_l, y_p, drop_intermediate=False)
    fpr = fpr[1:]
    tpr = tpr[1:]
    threshold = threshold[1:]
    auc = round(metrics.auc(fpr, tpr), 6)
    # print(auc)
    return auc

def cal_auc_pd_tau(detec_result,mask):
    detection_map = util.tensor_to_numpy(detec_result)
    detection_map = util.standard(detection_map)
    detection_map = np.clip(detection_map, 0, 1)
    gt = util.tensor_to_numpy(mask)
    y_l = np.reshape(gt, [-1, 1], order='F')
    y_p = np.reshape(detection_map, [-1, 1], order='F')
    fpr, tpr, threshold = metrics.roc_curve(y_l, y_p, drop_intermediate=False)
    fpr = fpr[1:]
    tpr = tpr[1:]
    threshold = threshold[1:]
    auc = round(metrics.auc(threshold, tpr), 6)
    # print(auc)
    return auc

def cal_auc_pf_tau(detec_result,mask):
    detection_map = util.tensor_to_numpy(detec_result)
    detection_map = util.standard(detection_map)
    detection_map = np.clip(detection_map, 0, 1)
    gt = util.tensor_to_numpy(mask)
    y_l = np.reshape(gt, [-1, 1], order='F')
    y_p = np.reshape(detection_map, [-1, 1], order='F')
    fpr, tpr, threshold = metrics.roc_curve(y_l, y_p, drop_intermediate=False)
    fpr = fpr[1:]
    tpr = tpr[1:]
    threshold = threshold[1:]
    auc = round(metrics.auc(threshold, fpr), 6)
    # print(auc)
    return auc

def cal(detection,gt,datasetname):
    AUC_pd_pf = cal_auc(detection, gt)
    AUC_pd = cal_auc_pd_tau(detection, gt)
    AUC_pf = cal_auc_pf_tau(detection, gt)
    AUCodp = AUC_pd_pf + AUC_pd - AUC_pf
    AUCsnpr = AUC_pd / AUC_pf
    print("{}的AUC ODP:{:.4f},AUC SNPR: {:.4f},AUC_pd_pf:{:.4f}，AUC_pd:{:.4f},AUC_pf:{:.4f}".format(datasetname,AUCodp,AUCsnpr,AUC_pd_pf,AUC_pd,AUC_pf))
