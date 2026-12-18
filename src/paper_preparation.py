"""Build editable draft components and audit their numeric values from saved evidence."""
import ast
import csv
import json
from pathlib import Path
import re
from statistics import mean, stdev
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

PAPER = Path("documentation/paper")
SUMMARY = Path("results/research_summary")
TABLES = SUMMARY / "tables"
BUDGET = SUMMARY / "remasker_budget_sensitivity"
MODELS = {"optimized_dae":"Optimized DAE", "iterative_forest":"Bounded iterative forest",
          "iterative_bayesian":"Iterative Bayes", "knn":"KNN", "mean":"Mean"}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


class Claims:
    def __init__(self):
        self.entries = []

    def add(self, claim, display, raw, phase, source, selector, aggregation="configuration or count"):
        self.entries.append(dict(claim_id=claim, display=display, full_precision=raw, phase=phase,
                                 aggregation=aggregation, source=str(Path(source).as_posix()), selector=selector,
                                 verification="verified"))
        return display

    def row(self, path, **selector):
        candidates = [(i,r) for i,r in enumerate(csv_rows(path),2)
                      if all(r[k]==str(v) for k,v in selector.items())]
        if len(candidates) != 1:
            raise ValueError(f"{path}, {selector}: expected one row; found {len(candidates)}")
        line, row = candidates[0]
        if row.get("source_line"):
            upstream = csv_rows(Path(row["source_path"]))[int(row["source_line"])-2]
            for key in ("mean","std","count","metric"):
                if key in upstream and key in row and upstream[key] != row[key]:
                    raise ValueError(f"Copied source value differs for {key}")
        return row, f"CSV line {line}; " + ", ".join(f"{k}={v}" for k,v in selector.items())

    def metric(self, claim, path, digits=3, scale=1, **selector):
        row, key = self.row(path, **selector)
        if row["count"] != "3":
            raise ValueError("Expected three seeds for aggregate metric")
        text = f"{float(row['mean'])*scale:.{digits}f} ± {float(row['std'])*scale:.{digits}f}"
        return self.add(claim,text,json.dumps({"mean":row["mean"],"sd":row["std"],"multiplier":scale}),
                        row["phase"],path,key,row["aggregation"])


def make_tables(c):
    i = []
    for name, strategy in (("Credit Card","group-safe random"),("Gas Sensor","random"),("Gas Sensor","chronological")):
        path = TABLES / "A_datasets.csv"
        row,key = c.row(path,dataset=name,strategy=strategy,seed=42)
        for seed in (123,2026):
            other,_ = c.row(path,dataset=name,strategy=strategy,seed=seed)
            if any(other[k]!=row[k] for k in ("rows","features","train","validation","test")):
                raise ValueError("Partition dimensions differ across seeds")
        fields = ("rows","features","train","validation","test")
        recorded = [c.add(f"I.{len(i)+1}.{k}",f"{int(row[k]):,}",row[k],"partition",path,key+"; "+k)
                    for k in fields]
        i.append([name,strategy,f"{recorded[0]} × {recorded[1]}"," / ".join(recorded[2:])])

    selection03 = Path("results/exp03_hyperparameter_tuning/final_selection.json")
    selection05 = Path("results/exp05_cross_dataset/selection.json")
    credit = json.loads(selection03.read_text())["selected"]
    gas = json.loads(selection05.read_text())
    ii = []
    for protocol in "AB":
        for dataset,path,record in (("Credit Card",selection03,credit[protocol]),
            ("Gas Sensor",selection05,next(r for r in gas["checkpoints"] if r["protocol"]==protocol and r["seed"]==42))):
            spec = record["spec"]
            if dataset=="Credit Card":
                widths = [46,*spec["hidden"],23]
            else:
                if record["architecture"] != gas["selected"][protocol]:
                    raise ValueError("Gas checkpoint is not the frozen selection")
                widths = spec["widths"]
            width = "–".join(map(str,widths))
            optimizer = f"{spec['learning_rate']:g} / {spec['batch_size']}"
            regular = f"{spec['dropout']:g} / {spec['weight_decay']:g}"
            budget = f"{spec['max_epochs']} / {spec['patience']}"
            values=[width,optimizer,regular,budget]
            c.add(f"II.{len(ii)+1}","; ".join(values),json.dumps(spec),"validation-selected configuration",
                  path,protocol+" selected spec")
            ii.append([dataset,protocol,*values])
    for n,(field,value) in enumerate((("alpha",.8),("dynamic_rate",.2)),1):
        for path, records in ((selection03,credit.values()),(selection05,gas["checkpoints"])):
            if any(r["spec"][field]!=value for r in records):
                raise ValueError(f"Inconsistent {field}")
            c.add(f"II.shared.{n}",str(value),str(value),"training configuration",path,f"selected spec {field}")

    iii = []
    for d,file in (("Credit Card","D_credit_mcar.csv"),("Gas Sensor","E_gas_mcar.csv")):
        source = TABLES / file
        grouping = {} if d=="Credit Card" else {"dataset":"Gas Sensor","strategy":"random"}
        for p in "AB":
            for rate in (20,50):
                cond=dict(grouping,protocol=p,requested_pct=rate)
                winner=min(MODELS,key=lambda m:float(c.row(source,**cond,model=m,metric="rmse")[0]["mean"]))
                for model in dict.fromkeys(("optimized_dae",winner)):
                    score=[c.metric(f"III.{len(iii)+1}.{metric}",source,**cond,model=model,metric=metric)
                           for metric in ("rmse","mae")]
                    iii.append([d,p,f"{rate}%",MODELS[model],*score])

    iv=[]
    for name,d,p in (("Credit Card","credit_card","B"),("Gas Sensor","gas_sensor","A")):
        source=TABLES/"H_matched_mechanisms.csv"
        for rate in (20,40):
            for model in ("optimized_dae","iterative_forest" if d=="credit_card" else "knn"):
                values=[c.metric(f"IV.{len(iv)+1}.{m}.{metric}",source,dataset=d,protocol=p,requested_pct=rate,
                                 model=model,mechanism=m,metric=metric)
                        for m in ("MCAR","MAR") for metric in ("rmse","mae")]
                iv.append([name,p,f"{rate}%",MODELS[model],*values])

    v = []
    for d in ("Credit Card","Gas Sensor"):
        for p in "AB":
            name = "" if d=="Credit Card" else d
            strat = "" if d=="Credit Card" else "random"
            score = c.metric(f"V.{len(v)+1}.time",TABLES/"J_inference_timing.csv",digits=1,scale=1000,
                             dataset=name,strategy=strat,protocol=p,model="optimized_dae",requested_pct=20,
                             metric="inference_median_seconds")
            model = credit[p] if d=="Credit Card" else next(r for r in gas["checkpoints"] if r["protocol"]==p and r["seed"]==42)
            params=c.add(f"V.{len(v)+1}.params",f"{model['parameters']:,}",model["parameters"],
                         "configuration",selection03 if d=="Credit Card" else selection05,f"{p} selected parameters")
            v.append([d,p,score,params])

    vi=[]
    source = BUDGET/"baseline_references.csv"
    for d in ("credit_card","gas_sensor"):
        for p in "AB":
            values=[]
            for label in ("original_best","extended_best","optimized_dae"):
                row,key=c.row(source,case=f"{d}_{p}_42",predictor=label)
                text=f"{float(row['rmse']):.3f} / {float(row['mae']):.3f}"
                values.append(c.add(f"VI.{len(vi)+1}.{label}",text,json.dumps([row["rmse"],row["mae"]]),
                                    "validation only",source,key,"seed 42 RMSE / MAE"))
            vi.append([d.replace("_"," ").title(),p,*values])

    return [
        ("I. Dataset characteristics and partitions",["Dataset","Split","Rows × features","Train / val / test"],i,
         "Identical counts across seeds. Gas chronological is a separate sensitivity."),
        ("II. Selected DAE architecture and training",["Dataset","Protocol","Layer widths","LR / batch","Dropout / decay","Epoch cap / patience"],ii,
         "Mask-aware, Adam and hybrid α=0.8. Dynamic corruption target 20%. Show Gas widths with the selected compact model."),
        ("III. Representative held-out MCAR",["Dataset","Protocol","Rate","Model","RMSE","MAE"],iii,
         "Seed mean ± sample SD. Optimized DAE plus lowest mean RMSE in the saved grid. Each row shows both error metrics. Credit Card uses Exp04 and Gas Sensor uses random Exp05. The 20% Credit Card predictions reuse Exp01/03."),
        ("IV. Selected matched MCAR and MAR",["Dataset","Protocol","Eligible rate","Model","MCAR RMSE","MCAR MAE","MAR RMSE","MAR MAE"],iv,
         "Held-out seed mean ± sample SD. Protected matched masks from Exp06. Nominal rate is over eligible cells."),
        ("V. Optimized DAE inference and size",["Dataset","Protocol","CPU transform (ms)","Trainable parameters"],v,
         "20% MCAR, mean ± sample SD of per-seed median transform time. Fixed Exp04/05 configuration. Test dimensions differ across datasets."),
        ("VI. ReMasker-inspired budget sensitivity",["Dataset","Protocol","Original best","Extended best","Frozen DAE"],vi,
         "Seed 42 validation only, RMSE / MAE. Both attention checkpoints selected by RMSE. This adds no held-out outcomes."),
    ]


def note_claims(c):
    controlled = TABLES/"C_loss_ablation.csv"
    per_seed = Path("results/exp03_hyperparameter_tuning/loss_ablation.csv")
    runs = [(r, json.loads(r["spec"])) for r in csv_rows(per_seed)]
    for p in "AB":
        offset = 0 if p=="A" else 4
        for i,(obj,alpha) in enumerate((("full",""),("hybrid","0.8")),1):
            conditions = dict(protocol=p,architecture="DAE-04",objective=obj,alpha=alpha,metric="validation_rmse")
            expected,_ = c.row(controlled,**conditions)
            scores = [float(r["validation_rmse"]) for r,spec in runs if r["protocol"]==p
                      and (spec["architecture"],spec["objective"],str(spec["alpha"] or "")) == ("DAE-04",obj,alpha)]
            if (len(scores)!=3 or abs(mean(scores)-float(expected["mean"]))>1e-12
                    or abs(stdev(scores)-float(expected["std"]))>1e-12):
                raise ValueError("Controlled loss figures differ from per-seed validation scores")
            c.metric(f"A{offset+i:02}",controlled,digits=4,protocol=p,architecture="DAE-04",
                     objective=obj,alpha=alpha,metric="validation_rmse")
        for i,exp in enumerate(("exp02_dae_architectures","exp03_hyperparameter_tuning"),3):
            source=Path("results")/exp/"metrics_summary.csv"
            keys={"architecture":"DAE-04"} if i==3 else {}
            row,key=c.row(source,protocol=p,metric="rmse",**keys)
            c.add(f"A{offset+i:02}",f"{float(row['mean']):.4f} ± {float(row['std']):.4f}",
                  json.dumps([row["mean"],row["std"]]),"held-out test",source,key,"seed mean and sample SD")
    for i,(p,rate) in enumerate(((p,r) for p in "AB" for r in (10,50)),1):
        source=TABLES/"F_forest_robustness.csv"
        row,key=c.row(source,protocol=p,requested_pct=rate,error="rmse",baseline="iterative_forest")
        c.add(f"R{i:02}",f"{float(row['credit_relative_mean_pct']):+.2f}%",row["credit_relative_mean_pct"],
              "held-out test",source,key,"mean paired seed-level relative RMSE gain")
    for p in "AB":
        for model in ("optimized_dae","knn","iterative_bayesian","iterative_forest"):
            c.metric(f"H1.{p}.{model}",TABLES/"D_credit_mcar.csv",digits=4,protocol=p,requested_pct=20,
                     model=model,metric="rmse")


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def paragraph(value, style="Normal"):
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr><w:r><w:t xml:space="preserve">{escape(value)}</w:t></w:r></w:p>'


def section(columns):
    return (f'<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="11906" w:h="16838"/>'
            f'<w:pgMar w:top="1080" w:right="1008" w:bottom="1080" w:left="1008" w:header="432" w:footer="432" w:gutter="0"/>'
            f'<w:cols w:num="{columns}" w:space="300"/></w:sectPr>')


def styles():
    definitions = {"Normal":(20,False,"left"), "Title":(36,True,"center"), "Byline":(20,False,"center"),
                   "Heading1":(24,True,"left"), "Heading2":(21,True,"left"), "Caption":(19,True,"left")}
    output=[]
    for name,(size,bold,align) in definitions.items():
        b = "<w:b/>" if bold else ""
        level = f'<w:outlineLvl w:val="{int(name[-1])-1}"/>' if name.startswith("Heading") else ""
        output.append(f'<w:style w:type="paragraph" w:styleId="{name}"><w:name w:val="{name}"/>'
                      f'<w:pPr><w:spacing w:after="80"/><w:jc w:val="{align}"/>{level}</w:pPr>'
                      f'<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>{b}'
                      f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr></w:style>')
    return f'<w:styles xmlns:w="{W}">'+"".join(output)+"</w:styles>"


def table(headers, records):
    width = 9820 // len(headers)
    cells=[]
    for i,row in enumerate([headers,*records]):
        parts = ''.join(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>'
                        +paragraph(value,"Caption" if i==0 else "Normal")+"</w:tc>" for value in row)
        cells.append("<w:tr>"+("<w:trPr><w:tblHeader/></w:trPr>" if i==0 else "")+parts+"</w:tr>")
    borders = "".join(f'<w:{edge} w:val="single" w:sz="3" w:color="A0A0A0"/>' for edge in
                      ("top","left","bottom","right","insideH","insideV"))
    return '<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>'+borders+"</w:tblBorders></w:tblPr>"+           "<w:tblGrid>"+f'<w:gridCol w:w="{width}"/>'*len(headers)+"</w:tblGrid>"+"".join(cells)+"</w:tbl>"


def math_run(text):
    return f'<m:r><m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def sub(base,index):
    return f"<m:sSub><m:e>{math_run(base)}</m:e><m:sub>{math_run(index)}</m:sub></m:sSub>"


def fraction(top,bottom):
    return f"<m:f><m:num>{top}</m:num><m:den>{bottom}</m:den></m:f>"


def root(value):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{value}</m:e></m:rad>'


def equations():
    z=sub("z","ij")
    estimate=sub("ẑ","ij")
    diff=estimate+math_run(" − ")+z
    sq="<m:sSup><m:e>"+math_run("(")+diff+math_run(")")+"</m:e><m:sup>"+math_run("2")+"</m:sup></m:sSup>"
    def error(group, term):
        return fraction(sub("∑","(i,j)∈"+group)+term,math_run("|"+group+"|"))
    return [
        ("Observation mask",sub("M","ij")+math_run(" = ")+sub("A","ij")+sub("D","ij")+math_run(" ∈ {0,1}")),
        ("Zero-filled standardized input",sub("z̃","ij")+math_run(" = ")+z+math_run(" if ")+sub("M","ij")+
         math_run(" = 1;  0 otherwise")),
        ("Mask concatenation",sub("u","i")+math_run(" = [")+sub("z̃","i")+math_run("; ")+sub("M","i")+math_run("]")),
        ("Reconstruction",sub("ẑ","i")+math_run(" = ")+sub("f","θ")+math_run("(")+sub("u","i")+math_run(")")),
        ("Missing-only MSE",sub("L","H")+math_run(" = ")+error("H",sq)),
        ("Visible-entry MSE",sub("L","V")+math_run(" = ")+error("V",sq)),
        ("Hybrid objective",math_run("L = 0.8")+sub("L","H")+math_run(" + 0.2")+sub("L","V")),
        ("Masked RMSE",math_run("RMSE = ")+root(error("T",sq))),
        ("Masked MAE",math_run("MAE = ")+error("T",math_run("|")+diff+math_run("|"))),
        ("Logistic MAR",sub("p","i")+math_run(" = ")+fraction(math_run("1"),math_run("1 + exp(−(a + b·")+sub("z","i,c")+math_run("))"))),
        ("Seed-paired relative RMSE gain",sub("g","s")+math_run(" = 100 ")+
         fraction(sub("RMSE","ref,s")+math_run(" − ")+sub("RMSE","DAE,s"),sub("RMSE","ref,s"))),
    ]


def write_docx(path, body, columns):
    document=f'<w:document xmlns:w="{W}" xmlns:m="{M}"><w:body>{body}{section(columns)}</w:body></w:document>'
    types='<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>'
    base="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    def rel(kind,target):
        return f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{base}/{kind}" Target="{target}"/></Relationships>'
    with ZipFile(path,"w",ZIP_DEFLATED) as archive:
        for name,xml in (("[Content_Types].xml",types),("_rels/.rels",rel("officeDocument","word/document.xml")),
            ("word/document.xml",document),("word/styles.xml",styles()),("word/_rels/document.xml.rels",rel("styles","styles.xml"))):
            ET.fromstring(xml)
            archive.writestr(name,xml)


def generate():
    ledger=Claims()
    tables=make_tables(ledger)
    note_claims(ledger)
    drafts=(PAPER/"student_draft.md").read_text(encoding="utf-8-sig").splitlines()
    references=[line.replace("*","") for line in (PAPER/"bibliography.md").read_text(encoding="utf-8-sig").splitlines()
                if re.match(r"^\[\d+\] ",line)]
    if len(references)!=9:
        raise ValueError("Expected the nine verified bibliography candidates")
    header="".join(paragraph(x,s) for x,s in (
        ("Missing Data Imputation Using Denoising Autoencoders","Title"),
        ("Ilyas Ezzahrioui and Rania Khaoudane","Byline"),
        ("School of Science and Engineering, Al Akhawayn University in Ifrane","Byline"),
        ("Computational Neural Networks","Byline"),
        ("Student drafting scaffold • Transfer to the official template before final layout","Byline")))
    header+=f"<w:p><w:pPr>{section(1)}</w:pPr></w:p>"
    body=[header]
    displays = {
        "A. Datasets and Preprocessing":"[Placement candidate: compact Table I, with key settings from Table II if space permits.]",
        "A. Architecture and Loss Ablation":"[Fig. 1 placement: controlled loss ablation, validation only.]",
        "B. Robustness to MCAR":"[Fig. 2 placement: Credit Card fixed-model MCAR robustness.]",
        "C. Cross-Dataset Evaluation":"[Table III placement: representative held-out MCAR comparison.]",
        "D. Structured Missingness":"[Table IV placement: selected protected matched MCAR/MAR results.]",
        "E. Computational Efficiency and Neural Comparison":"[Fig. 3 placement: accuracy and inference, or the smaller Table V.]",
    }
    for line in drafts:
        if line.startswith("## "):
            body.append(paragraph(line[3:],"Heading1"))
        elif line.startswith("### "):
            body.append(paragraph(line[4:],"Heading2"))
            if line[4:] in displays:
                body.append(paragraph(displays[line[4:]],"Caption"))
        elif line.startswith("[") and not line.startswith("[Expanded"):
            cue=line.split("] ",1)[0]
            if not cue.endswith("]"):
                cue+="]"
            body.append(paragraph(cue))
    for entry in references:
        body.append(paragraph(entry))
    write_docx(PAPER/"ieee_paper_scaffold.docx","".join(body),2)

    body=[paragraph("Editable paper components","Title"),
          paragraph("Move selected tables and native equations to the instructor-approved IEEE template.")]
    md=["# Publication table candidates","","Editable copies are in paper_components.docx. "
        "Full precision, phase and source keys are in claim_verification.csv.",""]
    for title,headers,rows,note in tables:
        body.extend((paragraph(title,"Heading2"),table(headers,rows),paragraph(note)))
        md.extend((f"## Table {title}","", "| "+" | ".join(headers)+" |",
                   "| "+" | ".join("---" for _ in headers)+" |",
                   *("| "+" | ".join(r)+" |" for r in rows),"",note,""))
    body.append(paragraph("Verified editable equations","Heading1"))
    for n,(title,math) in enumerate(equations(),1):
        body.extend((paragraph(f"({n}) {title}","Caption"),f"<w:p><m:oMathPara><m:oMath>{math}</m:oMath></m:oMathPara></w:p>"))
    body.append(paragraph("See equation_reference.md for target-set definitions and empty-group behavior."))
    write_docx(PAPER/"paper_components.docx","".join(body),1)
    (PAPER/"publication_tables.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    with (PAPER/"claim_verification.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(ledger.entries[0]))
        writer.writeheader()
        writer.writerows(ledger.entries)
    check_packages()
    print("Verified claim rows",len(ledger.entries))


def check_packages():
    for name, columns, math_count, table_count in (("ieee_paper_scaffold.docx",[1,2],0,0),
                                                   ("paper_components.docx",[1],11,6)):
        with ZipFile(PAPER/name) as archive:
            if archive.testzip():
                raise ValueError(f"Corrupt archive {name}")
            for part in archive.namelist():
                ET.fromstring(archive.read(part))
            doc = ET.fromstring(archive.read("word/document.xml"))
        namespaces = {"w":W,"m":M}
        counts = (len(doc.findall(".//m:oMath",namespaces)),len(doc.findall(".//w:tbl",namespaces)))
        if counts != (math_count,table_count):
            raise ValueError(f"Incorrect editable object counts in {name}: {counts}")
        actual = [int(x.get("{"+W+"}num")) for x in doc.findall(".//w:cols",namespaces)]
        if actual != columns:
            raise ValueError(f"Wrong section layout in {name}: {actual}")


if __name__=="__main__":
    generate()

