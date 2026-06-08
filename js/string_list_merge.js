import { app } from "../../../scripts/app.js";

app.registerExtension({
    name: "comfyui_apimart_gptimage2.string_list_merge",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "StringListMerge") return;

        const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        const origConfigure = nodeType.prototype.configure || LGraphNode.prototype.configure;

        let _configuring = false;
        nodeType.prototype.configure = function () {
            _configuring = true;
            try {
                return origConfigure.apply(this, arguments);
            } finally {
                _configuring = false;
            }
        };

        nodeType.prototype.onNodeCreated = function () {
            const self = this;
            if (origOnNodeCreated) {
                origOnNodeCreated.apply(self, arguments);
            }

            const strInputs = (self.inputs || []).filter(inp => inp.name && inp.name.startsWith("字符串"));
            while (strInputs.length < 2) {
                const num = strInputs.length + 1;
                self.addInput(`字符串${num}`, "STRING");
                strInputs.push(self.inputs[self.inputs.length - 1]);
            }
            self.setSize(self.computeSize());
        };

        nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
            try {
                if (origOnConnectionsChange) {
                    origOnConnectionsChange.apply(this, arguments);
                }

                if (type !== 1) return;
                if (!this.inputs || index >= this.inputs.length) return;
                if (app.configuringGraph || _configuring) return;
                if (this._in_connections_change) return;
                this._in_connections_change = true;

                const slot = this.inputs[index];
                if (!slot || !slot.name || !slot.name.startsWith("字符串")) {
                    this._in_connections_change = false;
                    return;
                }

                const strInputs = this.inputs.filter(
                    (inp) => inp.name && inp.name.startsWith("字符串")
                );
                if (strInputs.length === 0) {
                    this._in_connections_change = false;
                    return;
                }

                const lastStr = strInputs[strInputs.length - 1];

                if (connected) {
                    if (slot.name === lastStr.name) {
                        let maxNum = 0;
                        strInputs.forEach(r => {
                            const m = r.name.match(/字符串(\d+)/);
                            if (m) maxNum = Math.max(maxNum, parseInt(m[1]));
                        });
                        this.addInput(`字符串${maxNum + 1}`, "STRING");
                        this.setSize(this.computeSize());
                    }
                } else if (strInputs.length > 2) {
                    if (!lastStr.link) {
                        const idx = this.inputs.indexOf(lastStr);
                        if (idx >= 0) {
                            this.removeInput(idx);
                            this.setSize(this.computeSize());
                        }
                    }
                }

                this._in_connections_change = false;
            } catch (e) {
                console.error("[string_list_merge] error:", e);
            }
        };
    }
});