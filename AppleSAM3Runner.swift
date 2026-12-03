import Foundation
import CoreAI
import CoreAIImageSegmenter
import CoreAIShared
import ImageIO
import CoreGraphics

struct Request: Decodable {
    let image: String
    let prompt: String
    let output: String
    let imageKey: String?
    let scope: String?
}
struct NativeTiming: Encodable {
    var imageSeconds: Double = 0
    var textSeconds: Double = 0
    var detectSeconds: Double = 0
    var imageCacheHit = false
    var textCacheHit = false
}
struct Response: Encodable {
    let status: String
    var message: String? = nil
    var shape: [Int]? = nil
    var scores: [Float]? = nil
    var seconds: Double? = nil
    var timing: NativeTiming? = nil
}
func respond(_ r: Response) {
    if let data = try? JSONEncoder().encode(r), let s = String(data:data,encoding:.utf8) {
        FileHandle.standardOutput.write(Data((s+"\n").utf8))
    }
}
func now() -> Double { ProcessInfo.processInfo.systemUptime }
func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }
enum RunnerError: Error { case invalidImage, invalidOutput, invalidArguments, invalidModel(String) }

struct FeatureCache<Key:Hashable, Value> {
    var values: [Key:Value] = [:]
    var order: [Key] = []
    let capacity: Int
    mutating func get(_ key:Key) -> Value? {
        guard let value=values[key] else { return nil }
        order.removeAll{$0==key};order.append(key)
        return value
    }
    mutating func put(_ key:Key,_ value:Value) {
        order.removeAll{$0==key};order.append(key);values[key]=value
        while order.count>capacity { values.removeValue(forKey:order.removeFirst()) }
    }
    mutating func clear() { values.removeAll();order.removeAll() }
}

/// Three independently callable graphs from Apple's official Lite export.
/// Same preprocessing and text-padding convention as CoreAISegmentationEngine.
@MainActor final class NativeLite {
    let model: AIModel
    let imageEncode: InferenceFunction
    let textEncode: InferenceFunction
    let detect: InferenceFunction
    let pixelDescriptor: NDArrayDescriptor
    let tokenDescriptor: NDArrayDescriptor
    let attentionDescriptor: NDArrayDescriptor
    var imageCache=FeatureCache<String,NDArray>(capacity:12)
    var textCache=FeatureCache<[Int32],(NDArray,NDArray)>(capacity:8)
    var scope: String?
    init(bundle: ImageSegmentationBundle) async throws {
        let prepared=try await PreparedModel.prepare(at:bundle.modelURL)
        guard prepared.structure == .multiFunctionSegmenter else { throw RunnerError.invalidModel("Expected three-graph SAM 3 Lite") }
        model=prepared.model
        guard let i=try model.loadFunction(named:"image_encode"),
              let t=try model.loadFunction(named:"text_encode"),
              let d=try model.loadFunction(named:"detect"),
              let id=model.functionDescriptor(for:"image_encode"),
              let td=model.functionDescriptor(for:"text_encode"),
              let dd=model.functionDescriptor(for:"detect"),
              case .ndArray(let pixels)=id.inputDescriptor(of:"pixel_values"),
              case .ndArray(let tokens)=td.inputDescriptor(of:"input_ids"),
              case .ndArray(let attention)=dd.inputDescriptor(of:"attention_mask"),
              pixels.shape == [1,3,336,336],
              tokens.shape == [1,32],
              attention.shape.reduce(1,*) == 32 else { throw RunnerError.invalidModel("Unexpected SAM 3 Lite graph interface") }
        imageEncode=i;textEncode=t;detect=d
        pixelDescriptor=pixels;tokenDescriptor=tokens;attentionDescriptor=attention
    }
    func predict(image:CGImage,tokens:[Int32],imageKey:String?,scope nextScope:String?) async throws -> (SegmentationOutput,NativeTiming) {
        if scope != nextScope { imageCache.clear();scope=nextScope }
        var timing=NativeTiming()
        var start=now()
        let visual:NDArray
        if let key=imageKey,let cached=imageCache.get(key) {
            visual=cached;timing.imageCacheHit=true
        } else {
            let rgb=try ImagePreprocessor(targetSize:CGSize(width:336,height:336),mean:(0.5,0.5,0.5),std:(0.5,0.5,0.5),rescaleFactor:1).preprocessCHW(cgImage:image)
            var input=NDArray(descriptor:pixelDescriptor)
            fillFloatNDArray(&input,with:rgb)
            var outputs=try await imageEncode.run(inputs:["pixel_values":input])
            guard let v=outputs.remove("backbone_features")?.ndArray else { throw RunnerError.invalidOutput }
            visual=v
            if let key=imageKey { imageCache.put(key,v) }
        }
        timing.imageSeconds=now()-start
        start=now()
        let text:NDArray,attention:NDArray
        if let cached=textCache.get(tokens) {
            (text,attention)=cached;timing.textCacheHit=true
        } else {
            var input=NDArray(descriptor:tokenDescriptor)
            guard tokens.count==32 else { throw RunnerError.invalidArguments }
            fillNDArray(&input,as:Int32.self,with:tokens)
            var mask=NDArray(descriptor:attentionDescriptor)
            let end=tokens.firstIndex(of:CLIPTokenizer.eotTokenId) ?? 31
            let values=(0..<32).map{Float($0<=end ? 1 : 0)}
            if mask.scalarType == .int32 {fillNDArray(&mask,as:Int32.self,with:values.map(Int32.init))}
            else {fillFloatNDArray(&mask,with:values)}
            var outputs=try await textEncode.run(inputs:["input_ids":input])
            guard let v=outputs.remove("text_features")?.ndArray else {throw RunnerError.invalidOutput}
            text=v;attention=mask;textCache.put(tokens,(text,attention))
        }
        timing.textSeconds=now()-start
        start=now()
        var outputs=try await detect.run(inputs:["backbone_features":visual,"text_features":text,"attention_mask":attention])
        guard let masks=outputs.remove("pred_masks")?.ndArray,
              let boxes=outputs.remove("pred_boxes")?.ndArray,
              let logits=outputs.remove("pred_logits")?.ndArray,
              let presence=outputs.remove("presence_logits")?.ndArray,
              let semantic=outputs.remove("semantic_seg")?.ndArray else {throw RunnerError.invalidOutput}
        let result=SegmentationOutput(predictedMasks:flattenAsFloat(masks),masksShape:masks.shape,predictedBoxes:flattenAsFloat(boxes),
            predictedLogits:flattenAsFloat(logits),presenceLogits:flattenAsFloat(presence),semanticSegment:flattenAsFloat(semantic),semanticSegmentShape:semantic.shape)
        timing.detectSeconds=now()-start
        return (result,timing)
    }
}

@main struct Runner {
    @MainActor static func main() async {
        do {
            guard CommandLine.arguments.count == 2 else { throw RunnerError.invalidArguments }
            let bundle = try ImageSegmentationBundle(from:CommandLine.arguments[1])
            let tokenizer = try CLIPTokenizer(folder:bundle.tokenizerFolder)
            let params = SegmentationParameters(tokenizerContextLength:32)
            // The unmodified Apple reference engine remains available for parity tests.
            let referenceMode=ProcessInfo.processInfo.environment["MASKMLX_APPLE_REFERENCE"]=="1"
            let engine:CoreAISegmentationEngine?
            let native:NativeLite?
            if referenceMode {
                let ref=try await CoreAISegmentationEngine(parameters:params,modelURL:bundle.modelURL)
                guard ref.supportsTextQuery else {throw RunnerError.invalidArguments}
                try await ref.warmup()
                engine=ref;native=nil
            } else {
                let runner=try await NativeLite(bundle:bundle)
                // Specialize all graphs before reporting ready, with an ordinary text prompt.
                let cg=CGContext(data:nil,width:336,height:336,bitsPerComponent:8,bytesPerRow:336*4,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue)!
                guard let dummy=cg.makeImage() else {throw RunnerError.invalidImage}
                _=try await runner.predict(image:dummy,tokens:tokenizer.encode("object",contextLength:32),imageKey:nil,scope:nil)
                runner.textCache.clear()
                native=runner;engine=nil
            }
            respond(Response(status:"ready"))
            while let line = readLine() {
                do {
                    let req = try JSONDecoder().decode(Request.self,from:Data(line.utf8))
                    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath:req.image) as CFURL,nil),
                          let image = CGImageSourceCreateImageAtIndex(src,0,nil) else { throw RunnerError.invalidImage }
                    let start=now()
                    let tokens=tokenizer.encode(req.prompt,contextLength:32)
                    let raw:SegmentationOutput
                    let timing:NativeTiming?
                    if let native {
                        let result=try await native.predict(image:image,tokens:tokens,imageKey:req.imageKey,scope:req.scope)
                        raw=result.0;timing=result.1
                    } else if let engine {
                        raw=try await engine.segment(image:image,textQuery:.tokens([tokens]),parameters:params)
                        timing=nil
                    } else { throw RunnerError.invalidArguments }
                    let shape=raw.masksShape
                    guard shape.count==4,shape[0]==1,shape.allSatisfy({$0>0}),
                          raw.predictedMasks.count==shape.reduce(1,*),
                          raw.predictedLogits.count==shape[1],raw.presenceLogits.count==1,
                          raw.predictedMasks.allSatisfy({$0.isFinite}),
                          raw.predictedLogits.allSatisfy({$0.isFinite}),
                          raw.presenceLogits.allSatisfy({$0.isFinite}) else {throw RunnerError.invalidOutput}
                    let size=shape[2]*shape[3]
                    let presence=sigmoid(raw.presenceLogits[0])
                    var scores:[Float]=[]
                    var retained:[Float]=[]
                    for i in 0..<shape[1] {
                        let score=sigmoid(raw.predictedLogits[i])*presence
                        if score>0.35 {
                            scores.append(score)
                            retained.append(contentsOf:raw.predictedMasks[(i*size)..<((i+1)*size)])
                        }
                    }
                    try retained.withUnsafeBytes {try Data($0).write(to:URL(fileURLWithPath:req.output),options:.atomic)}
                    respond(Response(status:"ok",shape:[scores.count,shape[2],shape[3]],scores:scores,seconds:now()-start,timing:timing))
                } catch {respond(Response(status:"error",message:String(describing:error)))}
            }
        } catch {respond(Response(status:"error",message:String(describing:error)))}
    }
}
