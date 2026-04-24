using UnityEngine;
using UnityEngine.UI;
using System.Collections.Generic;
using TMPro;

// ==========================
// MAIN CLASS
// ==========================
public class ARWasteClassifierAllInOne : MonoBehaviour
{
    private Canvas canvas;
    private RawImage previewImage;
    private TextMeshProUGUI classificationText;
    private TextMeshProUGUI confidenceText;
    private Button captureButton;

    private AdvancedYOLOMockModel model;
    private AppStateManager stateManager;

    void Start()
    {
        AppLogger.Log("App Started");

        stateManager = new AppStateManager();
        stateManager.SetMode(AppMode.Startup);

        model = new AdvancedYOLOMockModel();

        CreateUI();
    }

    // ==========================
    // UI CREATION
    // ==========================
    void CreateUI()
    {
        GameObject canvasObj = new GameObject("Canvas");
        canvas = canvasObj.AddComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceOverlay;

        canvasObj.AddComponent<CanvasScaler>().uiScaleMode =
            CanvasScaler.ScaleMode.ScaleWithScreenSize;

        canvasObj.AddComponent<GraphicRaycaster>();

        GameObject panel = CreateUIObject("Panel", canvas.transform);
        panel.AddComponent<Image>().color = Color.white;

        SetFullStretch(panel);

        GameObject preview = CreateUIObject("Preview", panel.transform);
        previewImage = preview.AddComponent<RawImage>();
        SetAnchor(preview, 0.1f, 0.45f, 0.9f, 0.9f);

        classificationText = CreateText(
            "Classified as:\n<color=red><b>---</b></color>",
            40, 0.1f, 0.3f, 0.9f, 0.4f
        );

        confidenceText = CreateText(
            "Confidences:\n---",
            28, 0.1f, 0.1f, 0.9f, 0.28f
        );

        GameObject btn = CreateUIObject("Button", panel.transform);
        captureButton = btn.AddComponent<Button>();
        btn.AddComponent<Image>().color = new Color(0.2f, 0.6f, 0.2f);

        SetAnchor(btn, 0.2f, 0.02f, 0.8f, 0.08f);

        CreateButtonText(btn.transform, "Take Picture");

        captureButton.onClick.AddListener(OnCapture);

        stateManager.SetMode(AppMode.Ready);
    }

    void OnCapture()
    {
        AppLogger.Log("Capture Clicked");

        Texture2D img = GenerateImage();
        previewImage.texture = img;

        var result = model.Predict(img);
        ShowResult(result);
    }

    // ==========================
    // IMAGE + RESULT
    // ==========================
    Texture2D GenerateImage()
    {
        Texture2D tex = new Texture2D(256, 256);

        for (int x = 0; x < 256; x++)
        {
            for (int y = 0; y < 256; y++)
            {
                tex.SetPixel(x, y, Color.gray);
            }
        }

        tex.Apply();
        return tex;
    }

    void ShowResult(DetectionResult res)
    {
        classificationText.text =
            "Classified as:\n<color=red><b>" + res.label + "</b></color>";

        confidenceText.text = UIFormatter.Build(res.confidences);
    }

    // ==========================
    // UI HELPERS
    // ==========================
    GameObject CreateUIObject(string name, Transform parent)
    {
        GameObject obj = new GameObject(name);
        obj.transform.SetParent(parent);
        obj.AddComponent<RectTransform>();
        return obj;
    }

    TextMeshProUGUI CreateText(string txt, int size,
        float x1, float y1, float x2, float y2)
    {
        GameObject obj = CreateUIObject("Text", canvas.transform);
        TextMeshProUGUI t = obj.AddComponent<TextMeshProUGUI>();

        t.text = txt;
        t.fontSize = size;
        t.alignment = TextAlignmentOptions.Center;
        t.color = Color.black;

        SetAnchor(obj, x1, y1, x2, y2);

        return t;
    }

    void CreateButtonText(Transform parent, string txt)
    {
        GameObject obj = CreateUIObject("BtnText", parent);
        var t = obj.AddComponent<TextMeshProUGUI>();

        t.text = txt;
        t.fontSize = 30;
        t.alignment = TextAlignmentOptions.Center;
        t.color = Color.white;

        SetFullStretch(obj);
    }

    void SetAnchor(GameObject obj, float x1, float y1, float x2, float y2)
    {
        RectTransform r = obj.GetComponent<RectTransform>();
        r.anchorMin = new Vector2(x1, y1);
        r.anchorMax = new Vector2(x2, y2);
        r.offsetMin = Vector2.zero;
        r.offsetMax = Vector2.zero;
    }

    void SetFullStretch(GameObject obj)
    {
        RectTransform r = obj.GetComponent<RectTransform>();
        r.anchorMin = Vector2.zero;
        r.anchorMax = Vector2.one;
        r.offsetMin = Vector2.zero;
        r.offsetMax = Vector2.zero;
    }

    // ==========================
    // DATA CLASS
    // ==========================
    public class DetectionResult
    {
        public string label;
        public Dictionary<string, float> confidences;

        public DetectionResult(string l)
        {
            label = l;
            confidences = new Dictionary<string, float>();
        }
    }
}

// ==========================
// YOLO MOCK PIPELINE
// ==========================
public class AdvancedYOLOMockModel
{
    public ARWasteClassifierAllInOne.DetectionResult Predict(Texture2D img)
    {
        var scores = new Dictionary<string, float>()
        {
            {"Dangerous waste", 5f},
            {"Recyclable waste", 1f},
            {"Organic waste", 0.5f},
            {"Non-Recyclable waste", 0.2f}
        };

        var probs = Softmax(scores);
        string best = GetBest(probs);

        var res = new ARWasteClassifierAllInOne.DetectionResult(best);
        res.confidences = probs;

        return res;
    }

    Dictionary<string, float> Softmax(Dictionary<string, float> s)
    {
        Dictionary<string, float> r = new Dictionary<string, float>();
        float sum = 0;

        foreach (var v in s.Values)
            sum += Mathf.Exp(v);

        foreach (var kv in s)
            r[kv.Key] = Mathf.Exp(kv.Value) / sum;

        return r;
    }

    string GetBest(Dictionary<string, float> p)
    {
        string best = "";
        float max = -999;

        foreach (var kv in p)
        {
            if (kv.Value > max)
            {
                max = kv.Value;
                best = kv.Key;
            }
        }

        return best;
    }
}

// ==========================
// UTILITIES
// ==========================
public static class UIFormatter
{
    public static string Build(Dictionary<string, float> c)
    {
        string txt = "Confidences:\n";

        foreach (var kv in c)
        {
            txt += kv.Key + ": " +
                (kv.Value * 100f).ToString("F1") + "%\n";
        }

        return txt;
    }
}

// ==========================
// STATE + LOGGER
// ==========================
public enum AppMode { Startup, Ready }

public class AppStateManager
{
    private AppMode mode;

    public void SetMode(AppMode m)
    {
        mode = m;
        AppLogger.Log("Mode: " + m);
    }
}

public static class AppLogger
{
    public static void Log(string msg)
    {
        Debug.Log("[APP] " + msg);
    }
}
