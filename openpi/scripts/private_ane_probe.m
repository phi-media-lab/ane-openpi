#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <objc/runtime.h>

static mach_timebase_info_data_t g_timebase;

static double ticks_to_ms(uint64_t ticks) {
    return (double)ticks * g_timebase.numer / g_timebase.denom / 1e6;
}

static IOSurfaceRef create_surface(size_t bytes) {
    NSDictionary *props = @{
        (id)kIOSurfaceWidth : @(bytes),
        (id)kIOSurfaceHeight : @1,
        (id)kIOSurfaceBytesPerElement : @1,
        (id)kIOSurfaceBytesPerRow : @(bytes),
        (id)kIOSurfaceAllocSize : @(bytes),
        (id)kIOSurfacePixelFormat : @0,
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        mach_timebase_info(&g_timebase);

        if (argc < 5) {
            fprintf(stderr, "usage: %s <model.mil> <weight.bin> <input_bytes> <output_bytes> [output_json] [weights_base_offset]\n", argv[0]);
            return 2;
        }

        NSString *milPath = [NSString stringWithUTF8String:argv[1]];
        NSString *weightPath = [NSString stringWithUTF8String:argv[2]];
        size_t inputBytes = (size_t)strtoull(argv[3], NULL, 10);
        size_t outputBytes = (size_t)strtoull(argv[4], NULL, 10);
        NSString *outputJSON = argc >= 6 ? [NSString stringWithUTF8String:argv[5]] : nil;
        uint64_t weightsBaseOffset = argc >= 7 ? strtoull(argv[6], NULL, 10) : 0;

        NSMutableDictionary *result = [@{
            @"mil_path": milPath,
            @"weight_path": weightPath,
            @"input_bytes": @(inputBytes),
            @"output_bytes": @(outputBytes),
            @"weights_base_offset": @(weightsBaseOffset),
        } mutableCopy];

        void (^write_json)(void) = ^{
            if (!outputJSON) {
                return;
            }
            NSError *jsonError = nil;
            NSData *jsonData = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingPrettyPrinted error:&jsonError];
            if (!jsonData) {
                fprintf(stderr, "json encode failed: %s\n", [[jsonError description] UTF8String]);
                return;
            }
            [jsonData writeToFile:outputJSON atomically:YES];
        };

        NSData *milData = [NSData dataWithContentsOfFile:milPath];
        NSData *weightData = [NSData dataWithContentsOfFile:weightPath];
        if (!milData || !weightData) {
            fprintf(stderr, "failed to read inputs\n");
            return 3;
        }
        result[@"mil_size_bytes"] = @(milData.length);
        result[@"weight_size_bytes"] = @(weightData.length);
        write_json();

        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        Class descClass = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class modelClass = NSClassFromString(@"_ANEInMemoryModel");
        Class reqClass = NSClassFromString(@"_ANERequest");
        Class ioClass = NSClassFromString(@"_ANEIOSurfaceObject");
        if (!descClass || !modelClass || !reqClass || !ioClass) {
            fprintf(stderr, "failed to load private ANE classes\n");
            result[@"stage"] = @"class_lookup_failed";
            write_json();
            return 4;
        }

        NSDictionary *weights = @{@"@model_path/weights/weight.bin" : @{@"offset" : @(weightsBaseOffset), @"data" : weightData}};
        NSError *err = nil;
        id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
            descClass, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
        if (!desc) {
            fprintf(stderr, "modelWithMILText failed\n");
            result[@"stage"] = @"descriptor_failed";
            write_json();
            return 5;
        }

        id model = ((id(*)(Class, SEL, id))objc_msgSend)(modelClass, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) {
            fprintf(stderr, "inMemoryModelWithDescriptor failed\n");
            result[@"stage"] = @"model_failed";
            write_json();
            return 6;
        }

        id hexID = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexID];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"]
      withIntermediateDirectories:YES
                       attributes:nil
                            error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [weightData writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
        result[@"tmp_dir"] = tmpDir;
        write_json();

        uint64_t t0 = mach_absolute_time();
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, @selector(compileWithQoS:options:error:), 21, @{}, &err);
        result[@"compile_ms"] = @(ticks_to_ms(mach_absolute_time() - t0));
        result[@"stage"] = @"after_compile";
        if (err) {
            result[@"compile_error"] = [err description];
            err = nil;
        }
        write_json();
        if (!ok) {
            fprintf(stderr, "compile failed\n");
            return 7;
        }

        t0 = mach_absolute_time();
        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, @selector(loadWithQoS:options:error:), 21, @{}, &err);
        result[@"load_ms"] = @(ticks_to_ms(mach_absolute_time() - t0));
        result[@"stage"] = @"after_load";
        if (err) {
            result[@"load_error"] = [err description];
            err = nil;
        }
        write_json();
        if (!ok) {
            fprintf(stderr, "load failed\n");
            return 8;
        }

        IOSurfaceRef ioIn = create_surface(inputBytes);
        IOSurfaceRef ioOut = create_surface(outputBytes);
        IOSurfaceLock(ioIn, 0, NULL);
        memset(IOSurfaceGetBaseAddress(ioIn), 0, inputBytes);
        IOSurfaceUnlock(ioIn, 0, NULL);

        id wrappedIn = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(ioClass, @selector(objectWithIOSurface:), ioIn);
        id wrappedOut = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(ioClass, @selector(objectWithIOSurface:), ioOut);
        id req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            reqClass,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[ wrappedIn ], @[ @0 ], @[ wrappedOut ], @[ @0 ], nil, nil, @0);

        t0 = mach_absolute_time();
        ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &err);
        result[@"evaluate_ms"] = @(ticks_to_ms(mach_absolute_time() - t0));
        result[@"stage"] = @"after_evaluate";
        result[@"evaluate_ok"] = @(ok);
        if (err) {
            result[@"evaluate_error"] = [err description];
            err = nil;
        }
        write_json();

        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21, &err);
        if (ioIn) {
            CFRelease(ioIn);
        }
        if (ioOut) {
            CFRelease(ioOut);
        }
        [fm removeItemAtPath:tmpDir error:nil];

        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingPrettyPrinted error:nil];
        if (jsonData) {
            fwrite(jsonData.bytes, 1, jsonData.length, stdout);
            fputc('\n', stdout);
        }
    }
    return 0;
}
