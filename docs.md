## Technical Document: IPDR Anomaly Detection
Version: 1.0

---

### 1. Introduction
In mobile and internet networks, Userplane data (also known as IPDR) is one of the most critical sources for analyzing user behavior and potential network errors. The high volume of this data and the variety of services make manual anomaly detection nearly impossible.  
The goal of the IPDR Anomaly Detection project is to create an automated system that receives input records in Real-time and detects abnormal behavior.

System Output:
- Normal messages in the normal topic.
- Anomaly messages in the anomaly topic.
- This system is designed using Unsupervised ML, requiring no labeled data.

---

### 2. High-level Architecture
System Components:
- Producer $\rightarrow$ Sends IPDR data to the raw_data topic.
- Redpanda/Kafka $\rightarrow$ Messaging infrastructure.
- Router/Detector $\rightarrow$ Processing core and Anomaly Detection algorithms.
- normal / anomaly topics $\rightarrow$ Categorized output.
- Monitoring & Logging $\rightarrow$ System performance monitoring.

General Architecture:  

<div align="center">
  <div style="border: 2px solid #6abf69; padding: 10px; width: 150px; border-radius: 10px;">
    <strong>Producer</strong>
  </div>
  <br>
  <span>&#8595;</span>
  <br><br>
  
  <div style="border: 2px solid #6abf69; padding: 10px; width: 150px; border-radius: 10px;">
    <strong>raw_data</strong><br>
    <small>Redpanda Topic</small>
  </div>
  <br>
  <span>&#8595;</span>
  <br><br>

  <div style="border: 2px solid #6abf69; padding: 10px; width: 150px; border-radius: 10px;">
    <strong>Anomaly Detector</strong>
  </div>
  <br>
  <span>&#8601; &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; &#8600;</span>
  <br><br>

  <table style="border: none;">
    <tr>
      <td style="border: none; padding: 10px;">
        <div style="border: 2px solid #6abf69; padding: 10px; width: 120px; border-radius: 10px;">
          <strong>Normal</strong><br>
          <small>Redpanda Topic</small>
        </div>
      </td>
      <td style="border: none; padding: 20px;"></td>
      <td style="border: none; padding: 10px;">
        <div style="border: 2px solid #6abf69; padding: 10px; width: 120px; border-radius: 10px;">
          <strong>Anomalies</strong><br>
          <small>Redpanda Topic</small>
        </div>
      </td>
    </tr>
  </table>
</div>

---

### 3. Inputs   
System recieved Data as JSON file from raw_data Topic.   
```json
{
  "window_start": "2025-01-02 21:30:00",
    "window_end": "2025-01-02 21:45:00",
    "sessionid": 3976062797,
    "proto": 47,
    "service": "gre",
    "srcintf": "SRV_DP/SGI",
    "srcip": "192.225.48.1",
    "gw": "hamrah05",
    "srcport": 0,
    "dstintf": "SRV_DP/SGI",
    "dstip": "192.225.48.91",
    "dstport": 0,
    "duration": 10,
    "sentpkt": 1,
    "rcvdpkt": 0,
    "sent_mega_byte": 0.000198,
    "rcvd_mega_byte": 0,
    "duration_diff": "\\N",
    "sentpkt_diff": "\\N",
    "rcvdpkt_diff": "\\N",
    "sent_mega_byte_diff": "\\N",
    "rcvd_mega_byte_diff": "\\N",
    "sent_pps": "0.1",
    "rcvd_pps": "0",
    "sent_thr_kbps": "0.1584",
    "rcvd_thr_kbps": "0"
}
```

---

### 4. Feature Engineering
Before running the models, the system calculates significant values from the data:

**4.1 Duration Calculation**  

If the duration column exists, it is used. Otherwise, the difference between timestamps can be used.

**4.2 Rate Features Calculation**

For each record, the following are calculated:

> ul_mbps = sent_mega_byte / duration  
> dl_mbps = rcvd_mega_byte / duration
 

 These features are among the most important indicators for detecting abnormal user behavior.

**4.3 Removal of Invalid Records**

If duration $\le$ 0 or if one of the rate columns cannot be calculated, the record is removed.

**4.4 Service Normalization**

To reduce cardinality, only the first part of the service name is retained:

- gaming/pubg $\rightarrow$ gaming
- internet/http $\rightarrow$ internet

---

### 5. Algorithms
This project utilizes three major Unsupervised Learning algorithms:

**5.1 LSTM AE (Autoencoder)**

Goal: Time series prediction, KPIs, sequence-dependent behaviors.  
Suitable Data: Sequential data, ordered data, time-dependent streams.  
Output: Only anomalous records where anomaly_score > threshold.  

**5.2 Isolation Forest (IF)**

Goal: Identify points that deviate from the general data pattern.  
Operation: Based on Random Partitioning.  
Feature: Fast and suitable for large datasets.  
Role in Project: Detecting "global" anomalies where behavior differs from the entire network.  

**5.3 Local Outlier Factor (LOF)**

Goal: Detect points that are abnormal relative to their close neighbors.  
Suitable for: Local anomalies.  
Sensitivity: Sensitive to Density.  
Role in Project: Detecting anomalies where behavior differs within a small group.  

**5.4 Consensus Decision**

A record is considered an Anomaly only if:IF == -1 AND LOF == -1.   
This strategy increases output accuracy and reduces False Positives.

---

### 6. Detection Modes

The system operates in two modes:

**6.1 Vector Mode**

In this mode:
Data is converted into a complete Vector.  
Numerical Features: duration, ul_mbps, dl_mbps, packets.  
Categorical Features: service, srcintf, dstintf (processed via one-hot encoding or hashing).  
Then, IF and LOF are executed on this vector.  
Characteristics:  
High accuracy.  
Supports combined patterns.  
Suitable for voluminous data.  

**6.2 Combo Mode (Per Combo Detection)**

In this mode, records are grouped based on 3 keys:   srcintf, dstintf, service.   
For each group:
- If the record count is low $\rightarrow$ All are marked normal.
- If the record count is high $\rightarrow$ IF and LOF are run only on that specific group.  

***Advantage***:Abnormal behaviors within a specific service are detected very quickly.

***Final Logic***:The input data utilizes both modes. An anomaly label is applied to the data only if both modes detect an anomaly.

---

### 7. Algorithm Comparison

##### Algorithm Comparison: LSTM Autoencoder vs. IsolationForest + LOF

| Feature | LSTM Autoencoder | IsolationForest + LOF (Combo & Vector) |
| :--- | :--- | :--- |
| **Suitable Data Type** | Sequential data, ordered data, time-dependent streams | Tabular data, no time order needed |
| **Training Requirement** | ❗ **Yes** – Model must be trained and tuned | ❌ **No** – No training needed, just fits on the current batch |
| **Computational Complexity** | Very High (GPU is better) | Very Low – Completely lightweight and CPU-friendly |
| **Production Stability (Air-gapped)** | Hard – Needs saved models, compatible versions, heavy libraries | Very Easy – No need for a saved model |
| **Large Data Requirement** | High (Training Autoencoder is mandatory) | Low – Usable even with 50–100 records |
| **Complex Pattern Detection** | Excellent – Learns time dependencies and non-linear patterns | Limited – Based only on distance and point density |
| **Sensitivity to Scale** | High – Precise normalization and preprocessing required | Low – IF/LOF are relatively Scale-robust |
| **Short/Sudden Anomaly Detection** | Medium – Hard to detect if the window is large | Excellent – Since it checks every record or batch independently |
| **Real-time Capability** | Medium – Fast inference but heavy training | Excellent – Lightweight and suitable for Real-time streams |
| **Dependencies** | Heavy: `PyTorch` / `TensorFlow` | Light: `scikit-learn` + `numpy` |
| **Explainability** | Low – Deep layers $\rightarrow$ hard to explain | High – Distance, density, and IF/LOF scores are clear |
| **Best Use Scenario** | Time series forecasting, KPIs, sequence-dependent behaviors | IPDR data, instantaneous values, Point Outliers, single-record anomalies |
| **Worst Use Scenario** | Data without time order or low volume | Completely complex behaviors or long-term patterns |

---

### 8. Output Table

# Sample Anomaly Detection Outputs

| LOF + IF (Vector & Combo) | LSTM Auto-Encoder |
| :--- | :--- |
| <pre>{<br>  "window_start": "2025-01-02 12:45:00",<br>  "window_end": "2025-01-02 13:00:00",<br>  "service": "gre",<br>  "srcintf": "SRV_DP/SGI",<br>  "srcip": "192.226.28.7",<br>  "dstintf": "SRV_DP/SGI",<br>  "dstip": "192.226.28.157",<br>  "duration": 156394,<br>  "sentpkt": 1542481,<br>  "rcvdpkt": 1942708,<br>  "sent_mega_byte": 214.131465,<br>  "rcvd_mega_byte": 1562.595385,<br>  "vec_anom": true,<br>  "combo_anom": true,<br>  "final_consensus": true<br>}</pre> | <pre>{<br>  "window_start": "2025-01-01 21:45:00",<br>  "window_end": "2025-01-01 22:00:00",<br>  "service": "HTTP",<br>  "srcintf": "TO_MCI",<br>  "srcip": "192.20.52.69",<br>  "srcport": 53542,<br>  "dstintf": "SRV_DP/SGI",<br>  "dstip": "192.225.185.27",<br>  "duration": 271530,<br>  "sentpkt": 195259182,<br>  "rcvdpkt": 746428205,<br>  "sent_mega_byte": 7883.685934,<br>  "rcvd_mega_byte": 1022830.727169,<br>  "anomaly_score": 4.092792863849401,<br>  "detector": "lstm_ae"<br>}</pre> |
| <pre>{<br>  "window_start": "2025-01-01 03:15:00",<br>  "window_end": "2025-01-01 03:30:00",<br>  "service": "gre",<br>  "srcintf": "SRV_DP/SGI",<br>  "srcip": "192.226.28.26",<br>  "dstintf": "SRV_DP/SGI",<br>  "dstip": "192.226.29.234",<br>  "duration": 405858,<br>  "sentpkt": 37717922,<br>  "rcvdpkt": 52054832,<br>  "sent_mega_byte": 3642.182786,<br>  "rcvd_mega_byte": 41189.783298,<br>  "vec_anom": true,<br>  "combo_anom": true,<br>  "final_consensus": true<br>}</pre> | <pre>{<br>  "window_start": "2025-01-02 18:15:00",<br>  "window_end": "2025-01-02 18:30:00",<br>  "service": "HTTP",<br>  "srcintf": "TO_MCI",<br>  "srcip": "192.192.53.138",<br>  "srcport": 51119,<br>  "dstintf": "SRV_DP/SGI",<br>  "dstip": "192.224.72.16",<br>  "duration": 31660,<br>  "sentpkt": 11904,<br>  "rcvdpkt": 23251,<br>  "sent_mega_byte": 1.68693,<br>  "rcvd_mega_byte": 4.799987,<br>  "anomaly_score": 5.0044372689682755,<br>  "detector": "lstm_ae"<br>}</pre> |